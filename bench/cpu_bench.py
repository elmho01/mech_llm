#!/usr/bin/env python3
"""CPU solve speed against mesh size and thread count, through the pipeline's own solver (harnesses/solver_harness.py
on the CPU). Run it from the repository root in cad-env, with no campaign running:

    python bench/cpu_bench.py                                   # or in a notebook: %run bench/cpu_bench.py
    python bench/cpu_bench.py --nodes 25000 100000 --threads 1 8 16
    python bench/cpu_bench.py --record runs/.../sim_record.json # a particular part (default: the newest that solved)

The part, its supports, load and material come from a finished solve. It is meshed again at each node count and
solved once per thread count. Results are printed and saved to runs/cpu_bench/<stamp>.csv. Nothing else in runs/
is changed.

    nodes    what the mesher actually made (near the target, not exact)
    wall_s   the whole solve process, as a campaign would wait for it
    solve_s  the linear solve alone (preconditioner and CG); the rest is start-up, reading, assembly and stresses
    cores    CPU seconds / wall seconds: near 1 means the extra threads are not being used
    speedup  wall time of the first thread count at this size / this wall time
"""
import argparse
import csv
import datetime
import json
import os
import pathlib
import resource
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent.parent
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
COLUMNS = ("target", "nodes", "threads", "wall_s", "solve_s", "cpu_s", "cores", "speedup", "peak_ram_mb", "status")


def child(inp, out, threads):
    """One solve, run by the python that has torch: the harness unchanged, with its linear solve timed."""
    sys.path.insert(0, str(HERE / "harnesses"))
    import solver_harness
    import torchfem.sparse as sparse

    original = getattr(sparse, "sparse_solve", None)
    if original is not None:
        def timed(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                print(f"BENCH solve_s {time.perf_counter() - t0:.2f}", flush=True)
        sparse.sparse_solve = timed
    sys.argv = ["solver_harness.py", inp, out, threads]
    solver_harness.main()
    print(f"BENCH peak_ram_mb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}", flush=True)


def newest_record():
    """The newest solve that succeeded and still has its CAD file."""
    found = sorted(HERE.glob("runs/**/sim_record.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in found:
        try:
            record = json.loads(path.read_text())
            if (record["status"] == "success" and path.with_name("job.spec.json").is_file()
                    and pathlib.Path(record["inputs"]["step_path"]).is_file()):
                return path
        except (OSError, ValueError, KeyError):
            continue
    sys.exit("no finished solve under runs/: give one with --record")


def make_deck(step, spec, target, folder):
    """Mesh the part for about `target` nodes and write its deck. Returns (deck path, node count)."""
    from stages.tools import write_inp
    from core.runner import run_harness

    folder.mkdir(parents=True, exist_ok=True)
    msh, inp = folder / "mesh.msh", folder / "job.inp"
    # elements-across 1e9 and size floor 0.01: only the node target sets the element size
    r = run_harness("mesh", [step, msh, 1e9, 0.01, target], 300, book=False)
    if not r["ok"]:
        raise RuntimeError(f"mesher: {r['error']}")
    w = write_inp(msh, inp, spec["support_faces"], spec["load_faces"], spec["load_force_n"], spec["material"],
                  spec["support_dofs"], timeout_s=600)
    if not w["ok"]:
        raise RuntimeError(f"deck: {w['error']}")
    return inp, w["n_nodes"]


def solve(python, inp, threads, timeout_s):
    """Run one solve in its own process and measure it."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", **{k: str(threads) for k in THREAD_VARS}}
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    stdout, status = "", "ok"
    try:
        p = subprocess.run([python, str(HERE / "bench" / "cpu_bench.py"), "--child", str(inp),
                            str(inp.with_suffix(".solve.npz")), str(threads)],
                           env=env, capture_output=True, text=True, timeout=timeout_s)
        stdout = p.stdout
        if p.returncode != 0:
            lines = p.stderr.strip().splitlines()
            status = (lines[-1] if lines else f"exit code {p.returncode}")[:150]
    except subprocess.TimeoutExpired:
        status = "timeout"
    wall = time.perf_counter() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    seen = dict(line.split()[1:3] for line in stdout.splitlines() if line.startswith("BENCH "))
    return {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "cores": round(cpu / wall, 1),
            "solve_s": seen.get("solve_s", ""), "peak_ram_mb": seen.get("peak_ram_mb", ""), "status": status}


def main():
    ap = argparse.ArgumentParser(description="CPU solve speed against mesh size and thread count.")
    ap.add_argument("--nodes", type=int, nargs="+", default=[25_000, 50_000, 100_000, 200_000])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--record", type=pathlib.Path, help="a sim_record.json of a finished solve")
    ap.add_argument("--timeout", type=int, default=600, help="seconds for one solve")
    a = ap.parse_args()

    sys.path.insert(0, str(HERE))
    from stages.solver import solver_python

    record = (a.record or newest_record()).resolve()
    step = json.loads(record.read_text())["inputs"]["step_path"]
    spec = json.loads(record.with_name("job.spec.json").read_text())
    folder = HERE / "runs" / "cpu_bench" / datetime.datetime.now().strftime("%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    table = folder.with_suffix(".csv")
    print(f"part: {step}\nfrom: {record}\ncores on this machine: {os.cpu_count()}\nresults: {table}\n")
    print(" ".join(f"{c:>11}" for c in COLUMNS))

    too_slow = set()                  # thread counts that timed out: larger meshes would too
    with open(table, "w", newline="") as f:
        out = csv.DictWriter(f, COLUMNS)
        out.writeheader()
        for target in sorted(a.nodes):
            try:
                inp, nodes = make_deck(step, spec, target, folder / str(target))
            except RuntimeError as e:
                print(f"{target:>11} {e}")
                continue
            first = None
            for threads in a.threads:
                if threads in too_slow:
                    continue
                row = {"target": target, "nodes": nodes, "threads": threads,
                       **solve(solver_python(), inp, threads, a.timeout)}
                if row["status"] == "ok":
                    first = first or row["wall_s"]
                    row["speedup"] = round(first / row["wall_s"], 2)
                elif row["status"] == "timeout":
                    too_slow.add(threads)
                out.writerow(row)
                f.flush()
                print(" ".join(f"{str(row.get(c, '')):>11}" for c in COLUMNS), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(*sys.argv[2:5])
    else:
        main()
