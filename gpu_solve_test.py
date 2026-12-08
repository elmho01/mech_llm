#!/usr/bin/env python3
"""Does the GPU solve path give the same metrics as CalculiX, and from what mesh size is it faster?

Re-solves decks the pipeline has already made, once on the GPU (gpu_solver) and once with
CalculiX, and compares every stress and displacement metric. Run it from the mech_llm folder
with the pipeline's own python:
  python gpu_solve_test.py                     # picks decks of about 25k, 60k, 120k and 280k nodes under runs/
  python gpu_solve_test.py DECK_DIR [DECK_DIR ...]

The original files are not touched: each deck is copied to a temporary folder first.
"""
import argparse, json, pathlib, shutil, sys, tempfile

import numpy as np

from gpu_solver import run_gpu, gpu_metrics
from results import compute_metrics, parse_frd_stress, von_mises
from solver import run_ccx

TOL = 1e-3      # 0.1%
KEYS = ("max_disp_mm", "stiffness_n_per_mm", "stress_p99_mpa", "peak_stress_mpa",
        "design_stress_mpa", "safety_factor")
SIZES = (25_000, 60_000, 120_000, 280_000)


def record_of(deck_dir):
    path = deck_dir / "sim_record.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def pick_decks(root):
    """The successful solve closest to each size in SIZES."""
    found = []
    for inp in pathlib.Path(root).rglob("job.inp"):
        d = inp.parent
        if record_of(d).get("status") != "success" or not (d / "job.nodes.npz").is_file() \
                or not (d / "job.spec.json").is_file():
            continue
        with np.load(d / "job.nodes.npz") as n:
            found.append((len(n["ids"]), d))
    picked = []
    for size in SIZES:
        if found:
            best = min(found, key=lambda x: abs(x[0] - size))
            if best not in picked:
                picked.append(best)
    return [d for _, d in sorted(picked, key=lambda x: x[0])]


def compare(deck_dir, args, work):
    for name in ("job.inp", "job.nodes.npz", "job.spec.json"):
        if not (deck_dir / name).is_file():
            print(f"{deck_dir}: no {name}")
            return None
        shutil.copy(deck_dir / name, work / name)
    spec = json.loads((work / "job.spec.json").read_text())
    radius = record_of(deck_dir).get("inputs", {}).get("singular_radius_mm")
    radius = 3.0 if radius is None else radius
    with np.load(work / "job.nodes.npz") as n:
        n_nodes = len(n["ids"])
    print(f"\n{deck_dir}  ({n_nodes} nodes)", flush=True)

    # GPU first, while the model loaded before the test is still in GPU memory.
    g = run_gpu(work / "job.inp", timeout_s=args.timeout, n_cpus=args.threads)
    if not g["ok"]:
        print(f"  FAIL  GPU solve: {g['error']}")
        return False
    print(f"  GPU       {g['solve_s']:>8.1f} s   (peak {g['peak_gpu_mb']} MB held by torch)", flush=True)
    c = run_ccx(work / "job.inp", timeout_s=args.timeout, n_cpus=args.threads)
    if not c["ok"]:
        print(f"  FAIL  CalculiX: {c['error'][-300:]}")
        return False
    print(f"  CalculiX  {c['solve_s']:>8.1f} s")

    rest = (spec["material"], 1.0, spec["load_force_n"], radius)     # volume 1: mass is not compared
    gm = gpu_metrics(g["npz_path"], work / "job.nodes.npz", *rest)
    cm = compute_metrics(c["dat_path"], c["frd_path"], work / "job.nodes.npz", *rest)
    if not (gm["ok"] and cm["ok"]):
        print(f"  FAIL  metrics: GPU {gm.get('error', 'ok')} / CalculiX {cm.get('error', 'ok')}")
        return False

    ok = True
    print(f"  {'metric':<22}{'CalculiX':>12}{'GPU':>12}{'difference':>12}")
    for key in KEYS:
        a, b = cm["metrics"][key], gm["metrics"][key]
        if a is None or b is None:
            same = a is None and b is None
            print(f"  {key:<22}{str(a):>12}{str(b):>12}")
        else:
            diff = abs(b - a) / abs(a)
            same = diff <= TOL
            print(f"  {key:<22}{a:>12.5g}{b:>12.5g}{diff:>12.1e}")
        ok = ok and same

    # Every node, not only the largest: this checks the extrapolation to the nodes.
    ids, stress = parse_frd_stress(c["frd_path"])
    with np.load(g["npz_path"]) as d:
        gpu_ids, gpu_vm = d["node_ids"], von_mises(d["node_stress"])
    shared = np.isin(ids, gpu_ids)
    other = gpu_vm[np.searchsorted(gpu_ids, ids[shared])]
    worst = np.abs(other - von_mises(stress[shared])).max() / von_mises(stress).max()
    print(f"  {'any node, of the peak':<22}{'':>24}{worst:>12.1e}   ({shared.sum()} nodes)")
    ok = bool(ok and worst <= TOL and shared.sum() == len(gpu_ids))     # not a numpy bool: main() counts "is True"
    print(f"  {'PASS' if ok else 'FAIL'}")
    args.times.append((n_nodes, g["solve_s"], c["solve_s"]))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("deck_dir", nargs="*")
    ap.add_argument("--root", default="runs", help="where to look for decks when none are given")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds per solve")
    args = ap.parse_args()
    args.times = []

    decks = [pathlib.Path(d) for d in args.deck_dir] or pick_decks(args.root)
    if not decks:
        sys.exit(f"no finished solves found under {args.root}")

    results = []
    for deck in decks:
        with tempfile.TemporaryDirectory(prefix="gpu_solve_test_") as tmp:
            results.append(compare(deck.resolve(), args, pathlib.Path(tmp)))

    if args.times:
        print(f"\n{'nodes':>9}{'GPU s':>9}{'CalculiX s':>12}")
        for n, g, c in args.times:
            print(f"{n:>9}{g:>9.1f}{c:>12.1f}")
    good = sum(r is True for r in results)
    print(f"\n{good}/{len(results)} decks match CalculiX within {TOL:.1%}")
    sys.exit(0 if good == len(results) else 1)


if __name__ == "__main__":
    main()
