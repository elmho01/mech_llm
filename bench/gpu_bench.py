#!/usr/bin/env python3
"""GPU solve speed with and without the local model, through the pipeline's own solver (harnesses/gpu_harness.py).
Run it from the repository root in cad-env, with no campaign running and Ollama up:

    python bench/gpu_bench.py                                   # or in a notebook: %run bench/gpu_bench.py
    python bench/gpu_bench.py --nodes 150000 --states off busy
    python bench/gpu_bench.py --record runs/.../sim_record.json # a particular part (default: the newest that solved)

Each mesh is solved in three states of the local model:

    off      unloaded: it holds no GPU memory (the Ollama server may stay running)
    idle     loaded, not generating: it holds memory
    busy     loaded and generating the whole time, as when a design or setup call runs beside a solve

Results are printed and saved to runs/gpu_bench/<stamp>.csv. Models that were loaded at the start are loaded
again at the end.

    free_mb   GPU memory free just before the solve
    solve_s   the linear solve on the card
    wall_s    the whole solve process, including assembly on the CPU
    torch_mb  peak GPU memory torch allocated
    tok_s     tokens per second the model produced while the solve process ran (busy only)
    slowdown  solve_s / solve_s with the model off, same mesh
"""
import argparse
import contextlib
import csv
import datetime
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from bench.cpu_bench import THREAD_VARS, make_deck, newest_record   # noqa: E402

STATES = ("off", "idle", "busy")
COLUMNS = ("target", "nodes", "state", "free_mb", "solve_s", "wall_s", "torch_mb", "tok_s", "slowdown", "status")
PROMPT = "Write a long CadQuery script for a wooden desk and explain every line in detail."
BASELINE_S = 10


def post(base, path, body, timeout=600):
    request = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=timeout)


def loaded(base):
    with urllib.request.urlopen(base + "/api/ps", timeout=10) as r:
        return [m["name"] for m in json.load(r)["models"]]


def load(base, model, keep_alive="1h"):
    """A request with no prompt loads the model and generates nothing."""
    body = {"model": model}
    if keep_alive:
        body["keep_alive"] = keep_alive
    with post(base, "/api/generate", body) as r:
        r.read()


def unload(base):
    for name in loaded(base):
        with post(base, "/api/generate", {"model": name, "keep_alive": 0}) as r:
            r.read()
    deadline = time.time() + 60
    while loaded(base):
        if time.time() > deadline:
            raise RuntimeError("the model did not unload")
        time.sleep(1)
    time.sleep(3)                                  # the card frees the memory a moment later


class Generating:
    """Keeps the model generating on a thread while inside the block. .tokens counts what it has produced."""

    def __init__(self, base, model):
        self.base, self.model = base, model
        self.tokens, self.error = 0, None
        self.stop, self.started = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        body = {"model": self.model, "prompt": PROMPT, "stream": True, "keep_alive": "1h",
                "options": {"num_predict": 2048}}
        try:
            while not self.stop.is_set():
                with post(self.base, "/api/generate", body) as r:
                    for line in r:                 # one line per token; leaving the block cancels the request
                        if not json.loads(line).get("done"):
                            self.tokens += 1
                            self.started.set()
                        if self.stop.is_set():
                            break
        except (OSError, ValueError) as e:
            self.error = f"{type(e).__name__}: {e}"
            self.started.set()

    def __enter__(self):
        self.thread.start()
        if not self.started.wait(300) or self.error:
            self.stop.set()
            raise RuntimeError(f"the model did not start generating: {self.error or 'no token in 300 s'}")
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(30)


def smi(*args):
    p = subprocess.run(["nvidia-smi", "--id=0", *args, "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=30, check=True)
    return p.stdout.strip()


def solve(python, inp, threads, timeout_s):
    """Run one GPU solve in its own process, as a campaign does."""
    env = {**os.environ, **{k: str(threads) for k in THREAD_VARS}}
    out = inp.with_suffix(".solve.npz")
    row = {"free_mb": smi("--query-gpu=memory.free"), "status": "ok"}
    t0 = time.perf_counter()
    try:
        p = subprocess.run([python, str(HERE / "harnesses" / "gpu_harness.py"), str(inp), str(out),
                            str(threads), "cuda"], env=env, capture_output=True, text=True, timeout=timeout_s)
        if p.returncode != 0:
            lines = p.stderr.strip().splitlines()
            row["status"] = (lines[-1] if lines else f"exit code {p.returncode}")[:150]
        else:
            report = json.loads(p.stdout.strip().splitlines()[-1])
            row["solve_s"], row["torch_mb"] = report["gpu_solve_s"], report["peak_gpu_mb"]
    except subprocess.TimeoutExpired:
        row["status"] = "timeout"
    row["wall_s"] = round(time.perf_counter() - t0, 1)
    return row


def local_model():
    """(Ollama address, model name) as the pipeline is configured."""
    from core import llm

    cfg = llm.config()
    profile = cfg["profiles"][os.environ.get("MECH_LLM_PROFILE") or cfg["default_profile"]]
    for role in ("builder", "setup"):
        backend = cfg["backends"][profile[role]["backend"]]
        if backend["type"] == "ollama":
            return backend["base_url"].rstrip("/"), profile[role]["model"]
    return "http://localhost:11434", None


def main():
    ap = argparse.ArgumentParser(description="GPU solve speed with the local model off, idle and busy.")
    ap.add_argument("--nodes", type=int, nargs="+", default=[200_000, 500_000, 1_000_000])
    ap.add_argument("--states", nargs="+", choices=STATES, default=list(STATES))
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for assembly (rules and mixed use 4)")
    ap.add_argument("--model", help="Ollama model (default: the pipeline's builder model)")
    ap.add_argument("--record", type=pathlib.Path, help="a sim_record.json of a finished solve")
    ap.add_argument("--timeout", type=int, default=900, help="seconds for one solve")
    a = ap.parse_args()

    from stages.gpu_solver import gpu_python

    if subprocess.run(["pgrep", "-f", "python.*(run_campaign|live_campaign)\\.py"],
                      capture_output=True).returncode == 0:
        sys.exit("a campaign is running: this would unload its model and take its GPU")
    base, model = local_model()
    model = a.model or model
    if model is None:
        sys.exit("no local model is configured: give one with --model")
    try:
        before = loaded(base)
    except OSError as e:
        sys.exit(f"Ollama does not answer at {base} ({e}). Start it: the 'off' state unloads the model itself.")

    record = (a.record or newest_record()).resolve()
    step = json.loads(record.read_text())["inputs"]["step_path"]
    spec = json.loads(record.with_name("job.spec.json").read_text())
    folder = HERE / "runs" / "gpu_bench" / datetime.datetime.now().strftime("%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    table = folder.with_suffix(".csv")
    print(f"part: {step}\nfrom: {record}\nmodel: {model}\nresults: {table}")
    print("other programs on the GPU (pid, name, MB):")
    print(smi("--query-compute-apps=pid,process_name,used_memory") or "none", "\n")

    meshes = []
    for target in sorted(a.nodes):
        print(f"meshing for about {target} nodes...", flush=True)
        try:
            inp, nodes = make_deck(step, spec, target, folder / str(target))
            meshes.append((target, inp, nodes))
        except RuntimeError as e:
            print(f"  {e}")

    rows, alone = [], {}
    print("\n" + " ".join(f"{c:>10}" for c in COLUMNS))
    try:
        with open(table, "w", newline="") as f:
            out = csv.DictWriter(f, COLUMNS)
            out.writeheader()
            for state in [s for s in STATES if s in a.states]:
                if state == "off":
                    unload(base)
                else:
                    load(base, model)
                if state == "busy":
                    with Generating(base, model) as g:
                        start = g.tokens
                        time.sleep(BASELINE_S)
                        print(f"model alone: {(g.tokens - start) / BASELINE_S:.1f} tokens/s", flush=True)
                for target, inp, nodes in meshes:
                    with Generating(base, model) if state == "busy" else contextlib.nullcontext() as g:
                        start, t0 = (g.tokens, time.perf_counter()) if g else (0, 0)
                        row = {"target": target, "nodes": nodes, "state": state,
                               **solve(gpu_python(), inp, a.threads, a.timeout)}
                        if g:
                            row["tok_s"] = round((g.tokens - start) / (time.perf_counter() - t0), 1)
                            if g.error:
                                row["status"] = f"{row['status']}; model stopped: {g.error}"[:150]
                    if row.get("solve_s"):
                        if state == "off":
                            alone[target] = row["solve_s"]
                        if alone.get(target):
                            row["slowdown"] = round(row["solve_s"] / alone[target], 2)
                    rows.append(row)
                    out.writerow(row)
                    f.flush()
                    print(" ".join(f"{str(row.get(c, '')):>10}" for c in COLUMNS), flush=True)
    finally:
        with contextlib.suppress(OSError, RuntimeError):
            unload(base)
            for name in before:
                load(base, name, keep_alive=None)

    ran = [s for s in STATES if s in a.states]
    print("\nsolve_s by mesh and model state")
    print(f"{'nodes':>10} " + " ".join(f"{s:>10}" for s in ran))
    for target, _, nodes in meshes:
        by_state = {r["state"]: r.get("solve_s") or "failed" for r in rows if r["target"] == target}
        print(f"{nodes:>10} " + " ".join(f"{str(by_state.get(s, '')):>10}" for s in ran))


if __name__ == "__main__":
    main()
