#!/usr/bin/env python3
"""How many torch-fem GPU solves fit alongside the CAD LLM?

1. Solves the deck once with the current CalculiX as the reference.
2. Keeps the CAD model generating on the GPU through Ollama.
3. Runs 1, 2, 3 ... torch-fem solves at once until something gives:
     a solve fails (usually out of GPU memory),
     a result differs from CalculiX,
     the model no longer sits fully on the GPU, or
     the model slows by more than --llm-drop percent.
Two layouts are tried: assembly on the GPU, and assembly on the CPU with only the
linear solve on the GPU (needs much less GPU memory).

Put this file in the mech_llm folder and run it with a python that has torch and torch-fem:
  ~/tfem-env/bin/python torchfem_capacity_test.py

Nothing in the pipeline is changed. Needs Ollama running, with nothing else using it.
"""
import argparse, json, os, pathlib, shutil, subprocess, sys, tempfile, threading, time
import urllib.request

import numpy as np

TOL = 1e-3      # 0.1% against CalculiX


# ------------------------------------------------------------------ deck
def read_deck(path):
    """Read a deck written by harnesses/inp_harness.py. Nodes no element uses are dropped."""
    nodes, elems, nsets, elastic, bounds, cloads = [], [], {}, None, [], []
    key, name = None, None
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            parts = [p.strip() for p in line.split(",")]
            key = parts[0].upper()
            if key == "*NSET":
                name = parts[1].split("=")[1]
                nsets[name] = []
            continue
        v = [x.strip() for x in line.split(",") if x.strip()]
        if key == "*NODE":
            nodes.append(v)
        elif key == "*ELEMENT":
            elems.append(v[1:])
        elif key == "*NSET":
            nsets[name] += v
        elif key == "*ELASTIC":
            elastic = (float(v[0]), float(v[1]))
        elif key == "*BOUNDARY":
            bounds.append((v[0], int(v[1])))
        elif key == "*CLOAD":
            cloads.append((int(v[0]), int(v[1]), float(v[2])))

    nodes = np.array(nodes, dtype=float)
    ids = nodes[:, 0].astype(np.int64)
    order = np.argsort(ids)
    ids, xyz = ids[order], nodes[order, 1:4]
    conn = np.array(elems, dtype=np.int64)
    if conn.shape[1] != 10:
        sys.exit("expected 10-node tetrahedra (C3D10)")
    used, inverse = np.unique(conn, return_inverse=True)
    xyz = xyz[np.searchsorted(ids, used)]
    conn = inverse.reshape(-1, 10)          # CalculiX and torch-fem order the 10 nodes alike

    fixed = np.zeros((len(used), 3), dtype=bool)
    for set_name, dof in bounds:
        members = np.array(nsets[set_name], dtype=np.int64)
        members = members[np.isin(members, used)]
        fixed[np.searchsorted(used, members), dof - 1] = True
    forces = np.zeros((len(used), 3))
    for nid, dof, value in cloads:
        if nid not in used:
            sys.exit(f"load on node {nid}, which no element uses")
        forces[np.searchsorted(used, nid), dof - 1] += value
    return {"xyz": xyz, "conn": conn, "fixed": fixed, "forces": forces,
            "E": np.array(elastic[0]), "nu": np.array(elastic[1])}


# ------------------------------------------------------------------ one worker process
def worker(args):
    out = {"solves": [], "error": None}
    try:
        import torch
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(args.threads)
        from torchfem import Solid
        from torchfem.materials import IsotropicElasticity3D
        from results import von_mises

        d = np.load(args.mesh)
        ref = json.loads(pathlib.Path(args.ref).read_text())
        torch.zeros(1, device="cuda")                      # create the GPU context now
        pathlib.Path(args.ready).touch()
        while not pathlib.Path(args.go).exists():
            time.sleep(0.05)

        dev = "cuda" if args.assembly == "gpu" else "cpu"
        torch.set_default_device(dev)
        for _ in range(args.repeat):
            t0 = time.time()
            model = Solid(torch.as_tensor(d["xyz"], device=dev),
                          torch.as_tensor(d["conn"], device=dev),
                          IsotropicElasticity3D(float(d["E"]), float(d["nu"])))
            fixed = torch.as_tensor(d["fixed"], device=dev)
            model.forces = torch.as_tensor(d["forces"], device=dev)
            model.constraints = fixed
            u, f, stress, _, _ = model.solve(method="cg", preconditioner="jacobi", stol=args.stol,
                                             device="cuda", aggregate_integration_points=False)
            t1 = time.time()

            u_np = u.cpu().numpy()
            s = stress.reshape(-1, 3, 3).cpu().numpy()
            six = np.stack([s[:, 0, 0], s[:, 1, 1], s[:, 2, 2], s[:, 0, 1], s[:, 0, 2], s[:, 1, 2]], axis=1)
            total = d["forces"].sum(axis=0)
            reaction = (f * fixed).sum(dim=0).cpu().numpy()
            res = {"max_disp": float(np.linalg.norm(u_np, axis=1).max()),
                   "p99": float(np.percentile(von_mises(six), 99))}
            out["solves"].append({
                "start": t0, "end": t1,
                "diff": max(abs(res[k] - ref[k]) / abs(ref[k]) for k in res),
                "residual": float(np.linalg.norm(reaction + total) / np.linalg.norm(total)),
                "torch_peak_mb": torch.cuda.max_memory_allocated() / 2**20})
            del model, u, f, stress, fixed
    except Exception as e:                                   # report it, the parent decides
        out["error"] = f"{type(e).__name__}: {e}"[:600]
    pathlib.Path(args.out).write_text(json.dumps(out))


# ------------------------------------------------------------------ the LLM and the GPU monitor
def http(url, body=None, timeout=600):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def generate(args, num_predict=768):
    prompt = ("Write a CadQuery script for a steel L-shaped wall bracket 80 x 60 x 40 mm, "
              "6 mm thick, with two 6.5 mm mounting holes and one 10 mm load hole.")
    t0 = time.time()
    r = http(args.host + "/api/generate", {
        "model": args.model, "prompt": prompt, "stream": False, "keep_alive": "30m",
        "options": {"num_ctx": args.num_ctx, "num_predict": num_predict, "temperature": 0}})
    tok_s = r["eval_count"] / r["eval_duration"] * 1e9 if r.get("eval_duration") else 0.0
    return t0, time.time(), tok_s


def model_on_gpu(args):
    """Share of the loaded model that is in GPU memory (1.0 = all of it)."""
    for m in http(args.host + "/api/ps").get("models", []):
        if m.get("name", "").split(":")[0] == args.model.split(":")[0]:
            return m.get("size_vram", 0) / m["size"]
    return 0.0


class LLMLoad(threading.Thread):
    def __init__(self, args):
        super().__init__(daemon=True)
        self.args, self.records, self.error = args, [], None
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                self.records.append(generate(self.args))
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                return

    def rate(self, t0, t1):
        inside = [r[2] for r in self.records if r[0] >= t0 and r[1] <= t1]
        overlap = [r[2] for r in self.records if r[1] > t0 and r[0] < t1]
        use = inside or overlap
        return sum(use) / len(use) if use else None


def gpu_memory_mb():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    used, total = q.stdout.splitlines()[0].split(",")
    return int(used), int(total)


# ------------------------------------------------------------------ one level: N solves at once
def run_level(args, n, assembly, work, llm):
    folder = pathlib.Path(tempfile.mkdtemp(prefix=f"{assembly}_{n}_", dir=work))
    go = folder / "go"
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads))
    if args.sm_percent:
        env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(args.sm_percent)
    procs = []
    for i in range(n):
        log = open(folder / f"{i}.log", "w")
        cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "--worker",
               "--mesh", str(work / "mesh.npz"), "--ref", str(work / "ref.json"),
               "--assembly", assembly, "--repeat", str(args.repeat), "--stol", str(args.stol),
               "--threads", str(args.threads), "--ready", str(folder / f"{i}.ready"),
               "--go", str(go), "--out", str(folder / f"{i}.json")]
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))

    deadline = time.time() + args.timeout
    while time.time() < deadline and any(
            p.poll() is None and not (folder / f"{i}.ready").exists() for i, p in enumerate(procs)):
        time.sleep(0.2)
    go.touch()
    t0, peak = time.time(), 0
    while time.time() < deadline and any(p.poll() is None for p in procs):
        peak = max(peak, gpu_memory_mb()[0])
        time.sleep(0.25)
    t1 = time.time()
    timed_out = any(p.poll() is None for p in procs)
    for p in procs:
        if p.poll() is None:
            p.kill()
        p.wait()

    solves, errors = [], []
    for i in range(n):
        path = folder / f"{i}.json"
        if path.exists():
            r = json.loads(path.read_text())
            solves += r["solves"]
            if r["error"]:
                errors.append(r["error"])
        else:
            errors.append("timeout" if timed_out else (folder / f"{i}.log").read_text()[-600:])
    return {"solves": solves, "errors": errors, "peak_mb": peak, "llm_tok_s": llm.rate(t0, t1)}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("deck_dir", nargs="?", default="runs/step9/threads/scratch_setup/attempt1_8")
    ap.add_argument("--model", default="cad_llm")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--assembly", choices=("both", "cpu", "gpu"), default="both")
    ap.add_argument("--max-parallel", type=int, default=8)
    ap.add_argument("--repeat", type=int, default=3, help="solves per process at each level")
    ap.add_argument("--stol", type=float, default=1e-10, help="CG tolerance")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads per process")
    ap.add_argument("--llm-drop", type=float, default=25.0, help="largest allowed LLM slowdown, percent")
    ap.add_argument("--sm-percent", type=int, help="SM cap per solve process (only with MPS running)")
    ap.add_argument("--timeout", type=float, default=1200.0, help="seconds per level")
    # used internally for the worker processes
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    for name in ("--mesh", "--ref", "--ready", "--go", "--out"):
        ap.add_argument(name, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args)

    from solver import run_ccx
    from results import parse_dat, von_mises

    deck = pathlib.Path(args.deck_dir).resolve() / "job.inp"
    if not deck.is_file():
        sys.exit(f"missing {deck}")
    check = subprocess.run([sys.executable, "-c", "import torch, torchfem; assert torch.cuda.is_available()"],
                           capture_output=True, text=True)
    if check.returncode:
        sys.exit("torch with CUDA and torch-fem are not usable from this python:\n" + check.stderr[-800:])
    mps = subprocess.run(["pgrep", "-f", "nvidia-cuda-mps-control"], capture_output=True).returncode == 0

    pathlib.Path("runs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tfem_test_", dir="runs") as tmp:
        work = pathlib.Path(tmp).resolve()

        print("reference solve with CalculiX ...", flush=True)
        shutil.copy(deck, work / "job.inp")
        r = run_ccx(work / "job.inp", timeout_s=900, n_cpus=args.threads)
        if not r["ok"]:
            sys.exit(f"CalculiX failed: {r['error']}")
        sec = parse_dat(r["dat_path"])
        ref = {"max_disp": float(np.linalg.norm(sec[("displacements", "NALL")][:, 1:4], axis=1).max()),
               "p99": float(np.percentile(von_mises(sec[("stresses", "EALL")][:, 2:8]), 99))}
        (work / "ref.json").write_text(json.dumps(ref))
        mesh = read_deck(deck)
        np.savez(work / "mesh.npz", **mesh)
        print(f"CalculiX: {r['solve_s']} s, max displacement {ref['max_disp']:.4g} mm, "
              f"p99 stress {ref['p99']:.4g} MPa")
        print(f"deck: {len(mesh['xyz'])} nodes, {len(mesh['conn'])} elements; MPS {'on' if mps else 'off'}")

        print("loading the CAD model ...", flush=True)
        generate(args, num_predict=8)
        share = model_on_gpu(args)
        if share < 0.999:
            sys.exit(f"only {share:.0%} of {args.model} is on the GPU before any solve; free GPU memory first")
        used, total = gpu_memory_mb()
        print(f"GPU memory with the model loaded: {used} of {total} MB ({total - used} MB free)")
        base = [generate(args)[2] for _ in range(3)]
        base = sum(base) / len(base)
        print(f"model alone: {base:.1f} tokens/s")

        llm = LLMLoad(args)
        llm.start()
        summary = {}
        layouts = ("cpu", "gpu") if args.assembly == "both" else (args.assembly,)
        for assembly in layouts:
            print(f"\n=== assembly on {assembly.upper()}, linear solve on GPU ===")
            print(f"{'at once':>7} {'ok':>6} {'s/solve':>8} {'solves/min':>10} {'peak MB':>8} "
                  f"{'LLM tok/s':>9}  result")
            passed, best = 0, (0.0, 0)
            for n in range(1, args.max_parallel + 1):
                lv = run_level(args, n, assembly, work, llm)
                s = lv["solves"]
                secs = float(np.mean([x["end"] - x["start"] for x in s])) if s else float("nan")
                per_min = (60 * len(s) / (max(x["end"] for x in s) - min(x["start"] for x in s))) if s else 0.0
                wrong = [x for x in s if x["diff"] > TOL or x["residual"] > 1e-3]
                share = model_on_gpu(args)
                rate = lv["llm_tok_s"]
                why = []
                if lv["errors"] or len(s) < n * args.repeat:
                    why.append("solve failed")
                if wrong:
                    why.append(f"{len(wrong)} differ from CalculiX (worst {max(x['diff'] for x in wrong):.1e})")
                if share < 0.999:
                    why.append(f"model only {share:.0%} on GPU")
                if llm.error:
                    why.append(f"LLM error: {llm.error}")
                elif rate is None or rate < base * (1 - args.llm_drop / 100):
                    why.append("LLM too slow")
                print(f"{n:>7} {len(s):>3}/{n * args.repeat:<2} {secs:>8.1f} {per_min:>10.2f} "
                      f"{lv['peak_mb']:>8} {rate or 0:>9.1f}  {'; '.join(why) or 'PASS'}", flush=True)
                if lv["errors"]:
                    print("          first error: " + lv["errors"][0].strip().replace("\n", " | ")[-400:])
                if why:
                    break
                passed = n
                best = max(best, (per_min, n))
            summary[assembly] = (passed, best)
        llm.stop.set()
        llm.join(timeout=120)

        print("\n=== summary ===")
        for assembly, (passed, (per_min, n)) in summary.items():
            if passed:
                print(f"assembly on {assembly}: up to {passed} at once; most throughput "
                      f"{per_min:.2f} solves/min at {n} at once")
            else:
                print(f"assembly on {assembly}: not even 1 solve passed")
        print(f"CalculiX on CPU for comparison: {r['solve_s']} s per solve")


if __name__ == "__main__":
    main()
