# gpu_solver.py
"""Solve a deck with torch-fem, on the GPU or on the CPU. Meshing and matrix assembly are on the CPU either way.

Solves are on the CPU unless settings/checks.json gpu.solve_on_gpu (or MECH_LLM_GPU_SOLVE=1) allows the card.
When it does: a solve goes to the GPU when the card has memory for it. When the card is busy it is solved on the CPU instead
(several threads, multigrid-preconditioned CG), and so is a solve whose GPU attempt failed. A mesh over
CPU_MAX_NODES waits for the GPU. gpu_policy.py, or the LLM scheduler, can send a launch to the CPU outright.
Environment variables:
  MECH_LLM_GPU_SOLVE      0 solves everything on the CPU, 1 lets solves use the GPU; unset: gpu.solve_on_gpu
  MECH_LLM_GPU_PYTHON     python that has torch and torch-fem (default ~/tfem-env/bin/python); used by both
  OLLAMA_URL              where to ask which models are loaded (default http://localhost:11434)

torch lives in its own environment, so the solve is a subprocess (harnesses/gpu_harness.py).

How many run on the card at once follows what it is doing (gpu_policy.py reads solves_that_fit()),
and the controller LLM sees the same reading (usage_report()). The mesh size is only known after
meshing, so each solve then reserves its own amount here. A loaded model holds its memory whether it is
generating or not.

With gpu_solve_handling "llm" in settings/modes.csv (--mode llm), a solve up to
CPU_MAX_NODES runs at once without reserving memory, and a GPU failure is reported to the
controller LLM instead of going to the CPU (exec_campaign sets MECH_LLM_LLM_CONTROL).

`python -m stages.gpu_solver` prints the current reading.
"""
import contextlib, fcntl, json, os, pathlib, subprocess, time, urllib.request, uuid

import numpy as np

from stages.results import metrics_from_fields
from core import checks
from core import stopper
from core.runner import run_measured

HARNESS = pathlib.Path(__file__).parent.parent / "harnesses" / "gpu_harness.py"
LOCK_PATH = "/tmp/mech_llm_gpu_solve.lock"
STATE_PATH = "/tmp/mech_llm_gpu_solves.json"      # what the running solves have reserved
# GPU memory of one solve. torch held 110, 280, 554 and 1354 MB at 24k, 60k, 121k and 282k nodes;
# the process as a whole took about 340 MB more than that at 282k.
BASE_MB, MB_PER_1000_NODES = 400, 5.0
_CHECKS = checks.load("gpu")
UNMESHED_MB = _CHECKS["unmeshed_mb"]        # assumed for a solve whose mesh does not exist yet (about 120k nodes)
MODEL_MB = _CHECKS["model_mb"]          # kept free for the local model when it is wanted but not loaded
CPU_MAX_NODES = _CHECKS["cpu_max_nodes"]   # a larger mesh waits for the GPU instead of being solved on the CPU


def gpu_python():
    return os.path.expanduser(os.environ.get("MECH_LLM_GPU_PYTHON", "~/tfem-env/bin/python"))


def use_gpu():
    """May a solve use the card."""
    env = os.environ.get("MECH_LLM_GPU_SOLVE")
    return env != "0" if env is not None else bool(_CHECKS["solve_on_gpu"])


def node_count(inp):
    """Mesh nodes of a written deck, or None when they cannot be read."""
    try:
        with np.load(pathlib.Path(inp).with_suffix(".nodes.npz")) as d:
            return len(d["ids"])
    except (OSError, ValueError, KeyError):
        return None


def large_mesh(inp):
    """Too large for the CPU: it is solved on the GPU, waiting for room."""
    return (node_count(inp) or 0) > CPU_MAX_NODES


def need_mb(inp):
    """Estimated GPU memory for a deck, from its node count."""
    return BASE_MB + MB_PER_1000_NODES * (node_count(inp) or 500_000) / 1000


def _smi(query):
    p = subprocess.run(["nvidia-smi", "--id=0", query, "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=30, check=True)
    return [[x.strip() for x in line.split(",")] for line in p.stdout.splitlines() if line.strip()]


def free_for_solves(held):
    """MB the card can still give: all of it, less what other programs use, less what the running
    solves reserved (whether or not they have allocated it yet)."""
    total, used = map(float, _smi("--query-gpu=memory.total,memory.used")[0])
    pids = {h["pid"] for h in held.values()}
    ours = sum(float(mb) for pid, mb in _smi("--query-compute-apps=pid,used_memory") if int(pid) in pids)
    return total - (used - ours) - sum(h["mb"] for h in held.values())


def llm_control():
    """True while a campaign in which the LLM decides is running (set by exec_campaign)."""
    return os.environ.get("MECH_LLM_LLM_CONTROL") == "1"


def gpu_reading():
    """The card as it is now, with no estimates added, or None without a reading."""
    try:
        total, used, busy = map(float, _smi("--query-gpu=memory.total,memory.used,utilization.gpu")[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return {"memory_total_mb": round(total), "memory_used_mb": round(used), "memory_free_mb": round(total - used),
            "busy_percent": round(busy), "models_loaded": loaded_models()}


def loaded_models():
    """Names of the models Ollama holds in memory, or None when it does not answer."""
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/ps"
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return [m["name"] for m in json.load(r)["models"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def usage_report(solves_running=0, models_wanted=False):
    """What the GPU is doing now, or None without a reading.
    solves_running: solve launches AuCaM has started; those with no reservation yet are assumed
    to need UNMESHED_MB. models_wanted: a design or setup launch is running or queued."""
    try:
        total, busy = map(float, _smi("--query-gpu=memory.total,utilization.gpu")[0])
        with _reservations() as held:
            free = free_for_solves(held)
            on_gpu = [round(min(h["mb"], total)) for h in held.values()]
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    models = loaded_models()
    free -= max(0, solves_running - len(on_gpu)) * UNMESHED_MB
    if models_wanted and models == []:
        free -= MODEL_MB
    free = max(0.0, free)
    return {"gpu_memory_total_mb": round(total), "gpu_memory_free_for_solves_mb": round(free),
            "gpu_busy_percent": round(busy), "local_models_loaded": models,
            "solves_holding_gpu_memory_mb": on_gpu, "more_solves_would_fit": int(free // UNMESHED_MB)}


def solves_that_fit(solves_running, models_wanted):
    """How many more solves the card has room for, or None without a reading."""
    report = usage_report(solves_running, models_wanted)
    return None if report is None else report["more_solves_would_fit"]


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


@contextlib.contextmanager
def _reservations():
    """{key: {mb, owner, pid}} of the running solves, shared by every process on this machine.
    Changes are saved on leaving. Entries of processes that died are dropped."""
    with open(LOCK_PATH, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            held = json.loads(pathlib.Path(STATE_PATH).read_text())
        except (OSError, ValueError):
            held = {}
        held = {k: v for k, v in held.items() if _alive(v["owner"])}
        yield held
        pathlib.Path(STATE_PATH).write_text(json.dumps(held))


class Busy(Exception):
    """The card has no room now and this solve does not wait."""


@contextlib.contextmanager
def gpu_memory(mb, wait=True):
    """Reserve `mb` on the card. wait=True: wait for the room; a solve is then never held back when no other is
    running (if it does not fit even then, it fails and the CPU takes over). wait=False: raise Busy unless the
    reading shows the room. mb=float("inf"): run alone."""
    key = uuid.uuid4().hex
    while True:
        stopper.check()                            # do not wait for room for a solve that was stopped
        with _reservations() as held:
            try:
                fits = (wait and not held) or free_for_solves(held) >= mb
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                fits = not held                    # no reading: one at a time
            if fits:
                held[key] = {"mb": mb, "owner": os.getpid(), "pid": 0}
        if fits:
            break
        if not wait:
            raise Busy()
        time.sleep(1)
    try:
        yield key
    finally:
        with _reservations() as held:
            held.pop(key, None)


def _run_harness(inp, out, device, timeout_s, n_cpus, on_start=None):
    """One attempt: (error or None, stdout, seconds of the subprocess). The subprocess's measured CPU time is
    booked by run_measured; on the GPU its elapsed time also counts as GPU time while it runs."""
    stdout, error = "", None
    t0 = time.time()
    out.unlink(missing_ok=True)
    try:
        p = run_measured([gpu_python(), str(HARNESS), str(inp), str(out), str(n_cpus), device],
                         role="solve_gpu" if device == "cuda" else "solve_cpu", threads=n_cpus, timeout_s=timeout_s,
                         on_start=on_start, gpu_live=device == "cuda")
        stdout = p.stdout
        if p.returncode != 0 or not out.is_file():
            error = p.stderr.strip()[-600:] or f"exit code {p.returncode}"
    except subprocess.TimeoutExpired:
        error = f"timeout after {timeout_s}s"
    except OSError as e:
        error = f"cannot start {gpu_python()}: {e}"
    return error, stdout, time.time() - t0


def _solve_once(inp, out, mb, timeout_s, n_cpus, wait=True, on_solve=None):
    """One GPU attempt: (error or None, stdout, seconds of the subprocess, seconds waiting for room). mb=None: do
    not wait or reserve. wait=False: raise Busy when the card has no room. on_solve(): called once the solve is
    about to run."""
    asked = time.time()
    with contextlib.nullcontext() if mb is None else gpu_memory(mb, wait) as key:
        def started(pid):
            if key:
                with _reservations() as held:
                    held[key]["pid"] = pid

        waited = time.time() - asked
        if on_solve:
            on_solve()
        error, stdout, seconds = _run_harness(inp, out, "cuda", timeout_s, n_cpus, on_start=started)
    return error, stdout, seconds, waited


def _gpu_seconds(error, stdout, seconds):
    """GPU time of one attempt: the time the harness measured inside torch-fem's linear solver, else (a failed
    attempt, or a torch-fem without the function the harness times) the subprocess's whole wall time."""
    if not error:
        try:
            measured = json.loads(stdout.strip().splitlines()[-1]).get("gpu_solve_s")
        except (ValueError, IndexError, AttributeError):
            measured = None
        if measured is not None:
            return float(measured)
    return seconds


def _result(error, stdout, out, times):
    if error:
        return {"ok": False, "stage": "solve", "error": error, **times}
    info = json.loads(stdout.strip().splitlines()[-1])
    return {"ok": True, "stage": "solve", "npz_path": str(out), **info, **times}


def run_gpu(inp_path, timeout_s=300, n_cpus=4, wait=True, on_solve=None):
    """Solve on the card. solve_s is the subprocess's wall time; gpu_s the time it used the card (_gpu_seconds);
    wait_s the time waiting for room. wait=False: when the card is busy, returns {"ok": False, "busy": True}.
    A solve that runs out of GPU memory beside others is tried once more, alone. When the LLM decides
    (llm_control), a solve up to CPU_MAX_NODES has no wait and no second try."""
    inp = pathlib.Path(inp_path).resolve()
    out = inp.with_suffix(".solve.npz")

    mb = None if llm_control() and not large_mesh(inp) else need_mb(inp)
    try:
        error, stdout, solve_s, wait_s = _solve_once(inp, out, mb, timeout_s, n_cpus, wait, on_solve)
    except Busy:
        return {"ok": False, "busy": True, "stage": "solve", "error": "the GPU is busy",
                "solve_s": 0.0, "wait_s": 0.0, "gpu_s": 0.0}
    gpu_s = _gpu_seconds(error, stdout, solve_s)
    if mb is not None and error and "out of memory" in error.lower() and wait:
        error, stdout, more_s, more_wait = _solve_once(inp, out, float("inf"), timeout_s, n_cpus)
        solve_s, wait_s = solve_s + more_s, wait_s + more_wait
        gpu_s += _gpu_seconds(error, stdout, more_s)
    times = {"solve_s": round(solve_s, 2), "wait_s": round(wait_s, 2), "gpu_s": round(gpu_s, 3)}
    return _result(error, stdout, out, times)


def run_cpu(inp_path, timeout_s=300, n_cpus=4):
    """Solve on the CPU with n_cpus threads. Same output as run_gpu."""
    inp = pathlib.Path(inp_path).resolve()
    out = inp.with_suffix(".solve.npz")
    error, stdout, solve_s = _run_harness(inp, out, "cpu", timeout_s, n_cpus)
    return _result(error, stdout, out, {"solve_s": round(solve_s, 2), "wait_s": 0.0, "gpu_s": 0.0})


def solve_metrics(npz_path, nodes_path, material, cad_volume_mm3, load_force_n,
                  singular_radius_mm=3.0, eq_tol=1e-3):
    """Metrics and checks (results.metrics_from_fields) from a solve's .npz file."""
    with np.load(npz_path) as d:
        return metrics_from_fields(d["u"], d["u_load"], d["reaction"], d["ip_stress"],
                                   d["node_ids"], d["node_stress"], nodes_path, material,
                                   cad_volume_mm3, load_force_n, singular_radius_mm, eq_tol)


if __name__ == "__main__":
    print(json.dumps(usage_report(), indent=2))
