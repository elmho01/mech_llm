#!/usr/bin/env python3
"""Parallel load test: local LLM writing CadQuery + CAD check, while a CPU solver load runs.

Question it answers: when the GPU Builder (Ollama) and the CAD tool run at the same time as the
CPU solver, does anything slow down or break?

Phases (each timed, with host CPU and GPU sampled once a second):
  A  Builder + CAD alone       N requests to Ollama, each reply built and checked in CadQuery
  B  CPU solver alone          until --min-solves have finished (real mode) or --sim-seconds (synthetic)
  C  Builder + CAD + solver    same N requests (same seeds), repeated until the solver has its
                               --min-solves, while the solver load runs the whole time

Then it compares A and C (LLM tokens/s, CAD time, CAD pass count, GPU clock) and B and C (solver
speed) and prints PASS / WARN / FAIL. Exit code 1 on FAIL.

Two solver loads:
  synthetic (default)  --sim-workers 8 single-threaded processes (memory streaming + matrix
                       multiply), a stand-in for CalculiX. Needs only numpy.
  real CalculiX        --inp path/to/job.inp  runs the real `ccx` on that deck, the way
                       solver.run_ccx does (cwd = the deck's folder, OMP_NUM_THREADS set).
                       --solves K runs K solves at once, each with --threads T OpenMP threads,
                       so K x T threads in total (campaign: parallel.solve x solver_threads).
                       Each concurrent solve works in its own copy of the deck's folder, because
                       ccx writes its output files next to the deck.

Usage (from the python that has cadquery, so the CAD step can run):
  python parallel_load_test.py --model <ollama model name>                 # synthetic load
  python parallel_load_test.py --inp runs/.../job.inp --threads 8          # real ccx, 8 threads
  python parallel_load_test.py --inp runs/.../job.inp --threads 8 --solves 3   # 24 threads
  python parallel_load_test.py --inp runs/.../job.inp --threads 1          # compare thread counts
  python parallel_load_test.py --no-cad                                     # skip the CadQuery step
  python parallel_load_test.py --cad-python /path/to/venv/bin/python

Without --model it uses the model Ollama already has loaded.
Needs: Python 3.8+, numpy (synthetic mode only). Optional: psutil (per-core CPU), nvidia-smi
(GPU stats), cadquery (CAD step), ccx (real mode).
"""
import os

# Keep a copy of the real environment for the CAD and ccx subprocesses, then pin BLAS/OpenMP to one
# thread BEFORE numpy is imported so every synthetic sim worker is exactly one thread.
_ORIG_ENV = dict(os.environ)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import multiprocessing as mp
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None

PROMPT = (
    "Write a CadQuery script for an L-shaped wall bracket: a 80 mm x 40 mm x 5 mm base plate with "
    "four 6 mm through holes near the corners, a 60 mm tall x 40 mm wide x 5 mm thick vertical "
    "flange rising from one 40 mm edge, a 4 mm fillet on the inside corner, and two triangular "
    "gussets 4 mm thick. Use only the cadquery package. Assign the final single solid to a "
    "variable named `result`. Reply with one python code block and nothing else."
)

CAD_WRAPPER = r"""
import sys, json, runpy, time
t = time.time()
try:
    ns = runpy.run_path(sys.argv[1])
    r = ns["result"]
    import cadquery as cq
    shape = r.val() if hasattr(r, "val") else r
    valid = bool(shape.isValid())
    vol = float(shape.Volume())
    nsol = len(r.solids().vals()) if hasattr(r, "solids") else 1
    cq.exporters.export(r, sys.argv[2])
    print(json.dumps({"ok": valid and vol > 0 and nsol == 1, "valid": valid, "volume": vol,
                      "solids": nsol, "inner_secs": time.time() - t}))
except Exception as e:
    print(json.dumps({"ok": False, "error": (type(e).__name__ + ": " + str(e))[:200],
                      "inner_secs": time.time() - t}))
"""


# ---------------------------------------------------------------- small helpers
def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def fmt(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def pct(new, old):
    if new is None or old is None or old == 0:
        return None
    return (new - old) / old * 100.0


# ---------------------------------------------------------------- host / GPU sampling
def _proc_stat():
    """(idle, total) jiffies from /proc/stat, or None when not on Linux."""
    try:
        with open("/proc/stat") as f:
            vals = [int(x) for x in f.readline().split()[1:]]
        return vals[3] + vals[4], sum(vals[:8])
    except Exception:
        return None


def gpu_sample():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        vals = [float(x) for x in out.split(",")]
        return dict(zip(("util", "mem_mb", "temp_c", "power_w", "sm_mhz"), vals))
    except Exception:
        return None


class Sampler(threading.Thread):
    def __init__(self, interval=1.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples = []
        self._halt = threading.Event()
        self._prev = _proc_stat()
        if psutil:
            psutil.cpu_percent(percpu=True)  # prime: first call always returns zeros

    def _cpu(self):
        if psutil:
            per = psutil.cpu_percent(percpu=True)
            return statistics.fmean(per), sum(1 for p in per if p >= 80)
        cur = _proc_stat()
        if cur is None or self._prev is None:
            return None, None
        d_idle, d_tot = cur[0] - self._prev[0], cur[1] - self._prev[1]
        self._prev = cur
        return (100.0 * (1 - d_idle / d_tot) if d_tot > 0 else None), None

    def run(self):
        while not self._halt.wait(self.interval):
            cpu, busy = self._cpu()
            self.samples.append({"t": time.time(), "cpu": cpu, "busy": busy, "gpu": gpu_sample()})

    def halt(self):
        self._halt.set()

    def window(self, t0, t1):
        s = [x for x in self.samples if t0 <= x["t"] <= t1]
        g = [x["gpu"] for x in s if x["gpu"]]

        def col(rows, k):
            return [r[k] for r in rows if r.get(k) is not None]

        return {
            "samples": len(s),
            "cpu_mean": mean(col(s, "cpu")), "cpu_max": max(col(s, "cpu"), default=None),
            "busy_mean": mean(col(s, "busy")), "busy_max": max(col(s, "busy"), default=None),
            "gpu_util": mean(col(g, "util")), "gpu_mem_mb": max(col(g, "mem_mb"), default=None),
            "gpu_temp_max": max(col(g, "temp_c"), default=None),
            "gpu_power_w": mean(col(g, "power_w")), "gpu_sm_mhz": mean(col(g, "sm_mhz")),
        }


# ---------------------------------------------------------------- solver load 1: synthetic workers
def sim_worker(idx, stop_evt, counters, n_elems):
    import numpy as np
    a = np.ones(n_elems)
    b = np.full(n_elems, 2.0)
    c = np.empty(n_elems)
    m = np.random.default_rng(idx).random((500, 500))
    k = 0
    while not stop_evt.is_set():
        np.multiply(b, 1.0001, out=c)   # streaming pass, memory-bandwidth bound like a sparse solve
        np.add(a, c, out=a)
        m @ m                           # compute-bound part
        k += 1
        counters[idx] = k


class Sim:
    kind = "synthetic"

    def __init__(self, workers, n_elems=4_000_000):
        self.ctx = mp.get_context("spawn")
        self.n = workers
        self.stop_evt = self.ctx.Event()
        self.counters = self.ctx.Array("d", workers, lock=False)
        self.procs = [
            self.ctx.Process(target=sim_worker, args=(i, self.stop_evt, self.counters, n_elems), daemon=True)
            for i in range(workers)
        ]

    def describe(self):
        return f"{self.n} synthetic single-thread workers"

    def start(self, timeout=60.0):
        for p in self.procs:
            p.start()
        deadline = time.time() + timeout
        while time.time() < deadline and min(self.counters) == 0:
            time.sleep(0.2)
        time.sleep(1.0)

    def total(self):
        return float(sum(self.counters))

    def enough(self):
        return True  # the Builder phase is exactly --requests long

    def begin(self):
        return self.total(), time.time()

    def end(self, tok):
        r0, t0 = tok
        dt = time.time() - t0
        return {"kind": "synthetic", "unit": "iterations/s",
                "rate": (self.total() - r0) / dt if dt > 0 else None}

    def wait_alone(self, args):
        time.sleep(args.sim_seconds)

    def stop(self):
        self.stop_evt.set()
        for p in self.procs:
            p.join(timeout=10)
        for p in self.procs:
            if p.is_alive():
                p.terminate()


# ---------------------------------------------------------------- solver load 2: real CalculiX
class CcxSim:
    """K concurrent slots, each looping real `ccx` solves of the same deck.

    Mirrors solver.run_ccx: delete old .dat/.frd, run `ccx <job name>` with cwd = the deck's folder
    and OMP_NUM_THREADS set, and call it a failure on a nonzero exit, an *ERROR line, or a missing
    "Job finished" line. Each slot works in its own copy of the deck's folder.
    """
    kind = "ccx"

    def __init__(self, inp, solves, threads, ccx_cmd, timeout_s, min_solves, tmpdir):
        self.inp = Path(inp).resolve()
        self.solves, self.threads, self.ccx_cmd = solves, threads, ccx_cmd
        self.timeout_s, self.min_solves = timeout_s, min_solves
        self.root = Path(tempfile.mkdtemp(prefix="ccx_", dir=tmpdir))
        self.results = []
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.procs = {}
        self.workers = []

    def describe(self):
        return (f"real ccx on {self.inp.name}: {self.solves} concurrent solve(s) x {self.threads} "
                f"thread(s) = {self.solves * self.threads} threads")

    def prepare(self, slots):
        ignore = shutil.ignore_patterns("*.frd", "*.dat", "*.sta", "*.cvg")
        for i in range(slots):
            shutil.copytree(self.inp.parent, self.root / f"slot{i}", ignore=ignore)

    def _solve_once(self, slot):
        inp = self.root / f"slot{slot}" / self.inp.name
        for suf in (".dat", ".frd"):
            inp.with_suffix(suf).unlink(missing_ok=True)
        env = dict(_ORIG_ENV, OMP_NUM_THREADS=str(self.threads))
        t0 = time.time()
        try:
            p = subprocess.Popen([self.ccx_cmd, inp.stem], cwd=str(inp.parent), env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except FileNotFoundError:
            return {"ok": False, "error": f"'{self.ccx_cmd}' not found on PATH", "solve_s": 0.0}
        self.procs[slot] = p
        try:
            out, err = p.communicate(timeout=self.timeout_s)
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            return {"ok": False, "error": f"timeout after {self.timeout_s}s", "solve_s": time.time() - t0}
        finally:
            self.procs.pop(slot, None)
        secs = time.time() - t0
        out, err = out or "", err or ""
        if p.returncode != 0 or "*ERROR" in (out + err) or "Job finished" not in out:
            return {"ok": False, "error": (out + err)[-300:], "solve_s": secs}
        return {"ok": True, "error": None, "solve_s": secs}

    def _loop(self, slot):
        while not self.stop_evt.is_set():
            r = self._solve_once(slot)
            if self.stop_evt.is_set():
                break  # killed or finished after stop: not part of any measurement
            r["end"] = time.time()
            r["slot"] = slot
            with self.lock:
                self.results.append(r)
            if not r["ok"]:
                break  # a failing deck would only fail again; this slot stops

    def warmup(self):
        self.prepare(1)
        return self._solve_once(0)

    def start(self):
        self.prepare(self.solves)
        for i in range(self.solves):
            t = threading.Thread(target=self._loop, args=(i,), daemon=True)
            t.start()
            self.workers.append(t)

    def enough(self):
        with self.lock:
            n = len(self.results)
        return n >= self.min_solves or not any(t.is_alive() for t in self.workers)

    def begin(self):
        return time.time()

    def end(self, tok):
        with self.lock:
            rs = [r for r in self.results if r["end"] >= tok]
        ok = [r for r in rs if r["ok"]]
        return {"kind": "ccx", "unit": "s per solve", "n": len(ok), "failed": len(rs) - len(ok),
                "mean_solve_s": mean([r["solve_s"] for r in ok]),
                "errors": [r["error"] for r in rs if not r["ok"]][:2]}

    def wait_alone(self, args):
        t0 = time.time()
        while not self.enough() and time.time() - t0 < args.max_phase_seconds:
            time.sleep(0.5)

    def stop(self):
        self.stop_evt.set()
        for p in list(self.procs.values()):
            try:
                p.kill()
            except Exception:
                pass
        for t in self.workers:
            t.join(timeout=15)


def fmt_sim(m):
    if m["kind"] == "ccx":
        s = f"{m['n']} solves, mean {fmt(m['mean_solve_s'])}s"
        return s + (f", {m['failed']} FAILED" if m["failed"] else "")
    return f"{fmt(m['rate'])} iterations/s"


def sim_slowdown(alone, together):
    """Percent slower than alone (positive = slower, negative = faster)."""
    if alone["kind"] == "ccx":
        return pct(together["mean_solve_s"], alone["mean_solve_s"])
    d = pct(together["rate"], alone["rate"])
    return None if d is None else -d


# ---------------------------------------------------------------- Ollama
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never route localhost via a proxy


def normalize_host(h):
    h = h or "http://localhost:11434"
    if "://" not in h:
        h = "http://" + h
    h = h.replace("0.0.0.0", "localhost").rstrip("/")
    p = urllib.parse.urlparse(h)
    if p.port is None:
        h = f"{p.scheme}://{p.netloc}:11434"
    return h


def http_json(url, body=None, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.load(r)


def detect_model(host):
    for path, key in (("/api/ps", "models"), ("/api/tags", "models")):
        try:
            models = http_json(host + path).get(key) or []
            if models:
                return models[0].get("name") or models[0].get("model")
        except Exception:
            pass
    raise SystemExit("Could not find a model: pass --model, and check Ollama is running at " + host)


def generate(host, model, prompt, num_predict, num_ctx, seed, timeout, no_think=False):
    body = {
        "model": model, "prompt": prompt, "stream": False, "keep_alive": "10m",
        "options": {"temperature": 0, "seed": seed, "num_predict": num_predict, "num_ctx": num_ctx},
    }
    if no_think:
        body["think"] = False  # skip the reasoning phase so the reply is code within a small token cap
    t = time.time()
    try:
        r = http_json(host + "/api/generate", body, timeout)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "wall_s": time.time() - t}
    ev, ed = r.get("eval_count", 0), r.get("eval_duration", 0)
    ok = ev > 0 and ed > 0
    return {
        "ok": ok, "error": None if ok else "empty reply",
        "wall_s": time.time() - t,
        "tok_s": ev / (ed / 1e9) if ed else 0.0,
        "eval_count": ev,
        "prompt_s": r.get("prompt_eval_duration", 0) / 1e9,
        "load_s": r.get("load_duration", 0) / 1e9,
        "truncated": r.get("done_reason") == "length",
        "response": r.get("response", ""),
    }


# ---------------------------------------------------------------- CAD step
def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len)
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*)", text, re.S)  # reply cut off before the closing fence
    if m:
        return m.group(1)
    return text if ("cadquery" in text or "cq." in text) else ""


def cadquery_available(py):
    try:
        r = subprocess.run([py, "-c", "import cadquery"], capture_output=True, timeout=180, env=_ORIG_ENV)
        return r.returncode == 0
    except Exception:
        return False


def cad_check(code, py, tmpdir, tag, timeout):
    if not code.strip():
        return {"ok": False, "error": "no code found in reply", "secs": 0.0}
    script = Path(tmpdir) / f"design_{tag}.py"
    step = Path(tmpdir) / f"design_{tag}.step"
    script.write_text(code)
    t = time.time()
    try:
        p = subprocess.run([py, str(Path(tmpdir) / "cad_wrap.py"), str(script), str(step)],
                           capture_output=True, text=True, timeout=timeout, env=_ORIG_ENV)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout}s", "secs": time.time() - t}
    secs = time.time() - t  # wall time including interpreter start and the cadquery import
    lines = [ln for ln in p.stdout.strip().splitlines() if ln.startswith("{")]
    if not lines:
        err = (p.stderr.strip().splitlines() or ["no output"])[-1][:200]
        return {"ok": False, "error": err, "secs": secs}
    try:
        r = json.loads(lines[-1])
    except ValueError:
        return {"ok": False, "error": "unreadable CAD output", "secs": secs}
    r["secs"] = secs
    return r


# ---------------------------------------------------------------- phases
def run_gen_phase(args, host, model, cad_py, tmpdir, label, sim=None):
    """At least --requests requests. With a real-ccx `sim`, keep going until it has enough solves."""
    rows = []
    t_start = time.time()
    fails = 0
    i = 0
    while True:
        g = generate(host, model, PROMPT, args.num_predict, args.num_ctx, args.seed + i, args.timeout,
                     no_think=args.no_think)
        row = {k: v for k, v in g.items() if k != "response"}
        row["i"] = i
        if cad_py:
            if g["ok"]:
                row["cad"] = cad_check(extract_code(g["response"]), cad_py, tmpdir, f"{label}_{i}", args.cad_timeout)
            else:
                row["cad"] = None
        rows.append(row)
        cad_txt = ""
        if cad_py and row.get("cad"):
            cad_txt = f"  cad {'ok' if row['cad'].get('ok') else 'FAIL'} {row['cad'].get('secs', 0):.1f}s"
        if g["ok"]:
            fails = 0
            print(f"    [{label}] request {i + 1}: {g['tok_s']:.1f} tok/s, "
                  f"{g['eval_count']} tokens, {g['wall_s']:.1f}s{cad_txt}")
        else:
            fails += 1
            print(f"    [{label}] request {i + 1}: ERROR {g['error']}")
        i += 1
        if fails >= 3:
            print(f"    [{label}] stopping: 3 failed requests in a row")
            break
        if i >= args.requests and (sim is None or sim.enough()):
            break
        if time.time() - t_start > args.max_phase_seconds:
            print(f"    [{label}] stopping: --max-phase-seconds reached")
            break
    return rows


def gen_summary(rows):
    ok = [r for r in rows if r["ok"]]
    cads = [r["cad"] for r in rows if r.get("cad")]
    return {
        "requests": len(rows), "ok": len(ok),
        "tok_s": mean([r["tok_s"] for r in ok]),
        "wall_s": mean([r["wall_s"] for r in ok]),
        "truncated": sum(1 for r in ok if r.get("truncated")),
        "cad_runs": len(cads),
        "cad_ok": sum(1 for c in cads if c.get("ok")),
        "cad_secs": mean([c["secs"] for c in cads]),
        "cad_errors": [c.get("error") for c in cads if not c.get("ok") and c.get("error")],
    }


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=None, help="Ollama URL (default: $OLLAMA_HOST or http://localhost:11434)")
    ap.add_argument("--model", default=None, help="Ollama model (default: the one currently loaded)")
    ap.add_argument("--requests", type=int, default=3, help="generations per phase, at least (default 3)")
    ap.add_argument("--num-predict", type=int, default=768, help="max new tokens per request")
    ap.add_argument("--no-think", action="store_true",
                    help="send think=false so a reasoning model answers with code inside --num-predict "
                         "(the load numbers are the same; the campaign's Builder does think)")
    ap.add_argument("--num-ctx", type=int, default=16384,
                    help="context size; keep equal to the campaign's so the model is not reloaded (default 16384)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--no-cad", action="store_true", help="skip the CadQuery step")
    ap.add_argument("--cad-python", default=sys.executable, help="python that can import cadquery")
    ap.add_argument("--cad-timeout", type=float, default=120.0)
    ap.add_argument("--timeout", type=float, default=300.0, help="per Ollama request, seconds")
    ap.add_argument("--warn-pct", type=float, default=10.0, help="LLM tok/s drop that warns (default 10)")
    ap.add_argument("--fail-pct", type=float, default=25.0, help="LLM tok/s drop that fails (default 25)")
    ap.add_argument("--max-phase-seconds", type=float, default=600.0, help="safety cap on phases B and C")
    ap.add_argument("--out", default=None, help="JSON results path")
    # synthetic solver load
    ap.add_argument("--sim-workers", type=int, default=8, help="synthetic mode: worker processes")
    ap.add_argument("--sim-seconds", type=float, default=20.0, help="synthetic mode: length of phase B")
    # real CalculiX solver load
    ap.add_argument("--inp", default=None, help="real mode: a CalculiX deck (job.inp) to solve repeatedly")
    ap.add_argument("--solves", type=int, default=1, help="real mode: concurrent solves (default 1)")
    ap.add_argument("--threads", type=int, default=8, help="real mode: OMP_NUM_THREADS per solve (default 8)")
    ap.add_argument("--min-solves", type=int, default=3,
                    help="real mode: solves to finish in each of phases B and C (default 3)")
    ap.add_argument("--ccx-cmd", default="ccx", help="real mode: CalculiX command")
    ap.add_argument("--solve-timeout", type=float, default=600.0, help="real mode: per solve, seconds")
    args = ap.parse_args()

    if args.inp and not Path(args.inp).is_file():
        print(f"--inp not found: {args.inp}")
        return 2

    host = normalize_host(args.host or os.environ.get("OLLAMA_HOST"))
    model = args.model or detect_model(host)
    cad_py = None
    if not args.no_cad:
        if cadquery_available(args.cad_python):
            cad_py = args.cad_python
        else:
            print(f"NOTE: cadquery not importable with {args.cad_python}; CAD step skipped "
                  f"(use --cad-python or --no-cad).")

    tmp = tempfile.TemporaryDirectory(prefix="loadtest_")
    tmpdir = tmp.name
    (Path(tmpdir) / "cad_wrap.py").write_text(CAD_WRAPPER)

    def make_sim():
        if args.inp:
            return CcxSim(args.inp, args.solves, args.threads, args.ccx_cmd, args.solve_timeout,
                          args.min_solves, tmpdir)
        return Sim(args.sim_workers)

    print(f"Ollama {host}  model {model}  ctx {args.num_ctx}  requests/phase >= {args.requests}")
    print(f"Solver load: {make_sim().describe()}")
    print(f"CAD step {'on' if cad_py else 'off'}  host cores {os.cpu_count()}  "
          f"psutil {'yes' if psutil else 'no'}  nvidia-smi {'yes' if shutil.which('nvidia-smi') else 'no'}")
    if args.inp and args.solves * args.threads > (os.cpu_count() or 1):
        print(f"NOTE: {args.solves * args.threads} solver threads exceeds the {os.cpu_count()} host cores.")

    print("\nWarm-up (model load, cadquery import" + (", one ccx solve" if args.inp else "") + ")...")
    w = generate(host, model, "Say OK.", 8, args.num_ctx, 1, args.timeout)
    if not w["ok"]:
        print("Warm-up request failed:", w["error"])
        return 2
    print(f"  model ready (load {w.get('load_s', 0):.1f}s)")
    if cad_py:
        cad_check("import cadquery as cq\nresult = cq.Workplane('XY').box(1, 1, 1)\n",
                  cad_py, tmpdir, "warm", args.cad_timeout)
    if args.inp:
        wr = make_sim().warmup()
        if not wr["ok"]:
            print("Warm-up solve failed, so the deck does not run as given:")
            print("  " + str(wr["error"]))
            return 2
        print(f"  one ccx solve with {args.threads} thread(s): {wr['solve_s']:.1f}s")

    sampler = Sampler()
    sampler.start()
    try:
        print("\nPhase A: Builder + CAD alone")
        a0 = time.time()
        rows_a = run_gen_phase(args, host, model, cad_py, tmpdir, "A")
        a1 = time.time()
        time.sleep(2)

        print("\nPhase B: CPU solver load alone")
        sim = make_sim()
        try:
            sim.start()
            b_t0 = time.time()
            tok = sim.begin()
            sim.wait_alone(args)
            b_t1 = time.time()
            sim_alone = sim.end(tok)
        finally:
            sim.stop()
        print(f"    {fmt_sim(sim_alone)}")
        time.sleep(2)

        print("\nPhase C: Builder + CAD + CPU solver load together")
        sim = make_sim()
        try:
            sim.start()
            c_t0 = time.time()
            tok = sim.begin()
            rows_c = run_gen_phase(args, host, model, cad_py, tmpdir, "C", sim=sim)
            c_t1 = time.time()
            sim_together = sim.end(tok)
        finally:
            sim.stop()
        print(f"    {fmt_sim(sim_together)} while the Builder ran")
    finally:
        sampler.halt()
    time.sleep(0.2)

    sa, sc = gen_summary(rows_a), gen_summary(rows_c)
    win_a, win_b, win_c = sampler.window(a0, a1), sampler.window(b_t0, b_t1), sampler.window(c_t0, c_t1)

    # ---- report
    def row(label, a, b, nd=1):
        d = pct(b, a)
        ds = "n/a" if d is None else f"{d:+.1f}%"
        print(f"  {label:<30}{fmt(a, nd):>10}{fmt(b, nd):>12}{ds:>10}")

    print("\n" + "=" * 64)
    print(f"  {'':<30}{'alone':>10}{'together':>12}{'change':>10}")
    row("LLM tokens/s (mean)", sa["tok_s"], sc["tok_s"])
    row("LLM seconds per request", sa["wall_s"], sc["wall_s"])
    if cad_py:
        row("CAD check seconds (mean)", sa["cad_secs"], sc["cad_secs"])
        print(f"  {'CAD valid solids':<30}{str(sa['cad_ok']) + '/' + str(sa['cad_runs']):>10}"
              f"{str(sc['cad_ok']) + '/' + str(sc['cad_runs']):>12}")
    if sim_alone["kind"] == "ccx":
        row("CalculiX solve seconds (mean)", sim_alone["mean_solve_s"], sim_together["mean_solve_s"])
        print(f"  {'Solves finished':<30}{sim_alone['n']:>10}{sim_together['n']:>12}")
    else:
        row("Sim iterations/s", sim_alone["rate"], sim_together["rate"])
    row("GPU util % (mean)", win_a["gpu_util"], win_c["gpu_util"])
    row("GPU SM clock MHz (mean)", win_a["gpu_sm_mhz"], win_c["gpu_sm_mhz"], 0)
    row("GPU power W (mean)", win_a["gpu_power_w"], win_c["gpu_power_w"], 0)
    print(f"  GPU temp max C: alone {fmt(win_a['gpu_temp_max'], 0)}, together {fmt(win_c['gpu_temp_max'], 0)}; "
          f"VRAM max MB: {fmt(win_c['gpu_mem_mb'], 0)}")
    print(f"  Host CPU % mean (peak)  A alone {fmt(win_a['cpu_mean'])} ({fmt(win_a['cpu_max'])})   "
          f"B solver alone {fmt(win_b['cpu_mean'])} ({fmt(win_b['cpu_max'])})   "
          f"C together {fmt(win_c['cpu_mean'])} ({fmt(win_c['cpu_max'])})")
    if win_c["busy_max"] is not None:
        print(f"  Cores >=80% busy (peak): A {fmt(win_a['busy_max'], 0)}   B {fmt(win_b['busy_max'], 0)}   "
              f"C {fmt(win_c['busy_max'], 0)}  of {os.cpu_count()}")
    print("=" * 64)

    # ---- verdict
    checks = []

    def add(level, msg):
        checks.append((level, msg))

    if sa["ok"] < sa["requests"]:
        add("FAIL", f"baseline: {sa['requests'] - sa['ok']} Ollama request(s) failed even with no solver running")
    if sc["ok"] < sc["requests"]:
        add("FAIL", f"{sc['requests'] - sc['ok']} Ollama request(s) failed or timed out while the solver ran")

    d = pct(sc["tok_s"], sa["tok_s"])
    if d is not None:
        drop = -d
        if drop > args.fail_pct:
            add("FAIL", f"LLM tokens/s fell {drop:.1f}% with the solver running (fail above {args.fail_pct:.0f}%)")
        elif drop > args.warn_pct:
            add("WARN", f"LLM tokens/s fell {drop:.1f}% with the solver running (warn above {args.warn_pct:.0f}%)")
        else:
            add("PASS", f"LLM tokens/s change {d:+.1f}% with the solver running")

    if sim_alone["kind"] == "ccx":
        if sim_alone["failed"]:
            add("FAIL", f"baseline: {sim_alone['failed']} ccx solve(s) failed with no Builder running "
                        f"(errors: {sim_alone['errors']})")
        if sim_together["failed"]:
            add("FAIL", f"{sim_together['failed']} ccx solve(s) failed while the Builder ran "
                        f"(errors: {sim_together['errors']})")
        if sim_alone["mean_solve_s"] is None or sim_together["mean_solve_s"] is None:
            add("FAIL", "no ccx solve completed in phase B or C, so solver speed could not be compared")
    slow = sim_slowdown(sim_alone, sim_together)
    if slow is not None:
        what = "solve time rose" if sim_alone["kind"] == "ccx" else "sim throughput fell"
        if slow > 30:
            add("FAIL", f"{what} {slow:.1f}% while the Builder ran (fail above 30%)")
        elif slow > 15:
            add("WARN", f"{what} {slow:.1f}% while the Builder ran (warn above 15%)")
        else:
            add("PASS", f"solver speed change {-slow:+.1f}% while the Builder ran")

    cad_errs = sa["cad_errors"] + sc["cad_errors"]
    if cad_py and cad_errs and sa["cad_ok"] == 0 and sc["cad_ok"] == 0 \
            and all(e == "no code found in reply" for e in cad_errs):
        add("WARN", "CAD step NOT exercised: no reply contained code (a reasoning model used up "
                    "--num-predict). Rerun with --no-think, or raise --num-predict.")
    elif cad_py:
        if sc["cad_ok"] < sa["cad_ok"]:
            add("FAIL", f"CAD passes dropped from {sa['cad_ok']} to {sc['cad_ok']} with the solver running "
                        f"(errors: {sc['cad_errors'][:2]})")
        elif any("timeout" in (e or "") for e in sc["cad_errors"]):
            add("FAIL", "a CAD run timed out while the solver ran")
        else:
            add("PASS", f"CAD passes {sc['cad_ok']}/{sc['cad_runs']} together, {sa['cad_ok']}/{sa['cad_runs']} alone")
        d = pct(sc["cad_secs"], sa["cad_secs"])
        if d is not None and d > 50:
            add("WARN", f"CAD check took {d:.0f}% longer with the solver running")
        if sa["cad_ok"] < sa["cad_runs"]:
            add("WARN", f"{sa['cad_runs'] - sa['cad_ok']} CAD run(s) failed even alone; that is model output "
                        f"quality, not load (errors: {sa['cad_errors'][:2]})")

    d = pct(win_c["gpu_sm_mhz"], win_a["gpu_sm_mhz"])
    if d is not None and d < -10:
        add("WARN", f"GPU SM clock dropped {-d:.0f}% together (thermal or power limit?)")
    if win_c["gpu_temp_max"] is not None and win_c["gpu_temp_max"] >= 83:
        add("WARN", f"GPU reached {win_c['gpu_temp_max']:.0f} C together")
    if win_c["cpu_max"] is not None and win_c["cpu_max"] >= 95:
        add("WARN", f"host CPU peaked at {win_c['cpu_max']:.0f}%: no headroom left for the controller or other work")
    if sa["truncated"] or sc["truncated"]:
        add("WARN", "some replies hit --num-predict and were cut off; raise it if CAD failures are cut-off scripts")

    order = {"PASS": 0, "WARN": 1, "FAIL": 2}
    overall = max((c[0] for c in checks), key=lambda x: order[x], default="PASS")
    for level, msg in checks:
        print(f"  [{level}] {msg}")
    print(f"\nVERDICT: {overall}")

    out = Path(args.out) if args.out else Path(f"parallel_load_test_{datetime.now():%m%d_%H%M%S}.json")
    out.write_text(json.dumps({
        "args": vars(args), "model": model, "overall": overall,
        "checks": checks,
        "summary": {"alone": sa, "together": sc, "sim_alone": sim_alone, "sim_together": sim_together},
        "windows": {"A": win_a, "B": win_b, "C": win_c},
        "rows": {"A": rows_a, "C": rows_c},
    }, indent=1, default=str))
    print("wrote", out)
    tmp.cleanup()
    return 1 if overall == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
