"""Runs the subprocesses of the stages: the CAD, mesh and solve harnesses.

    run_process(cmd, role="cad", timeout_s=300)     like subprocess.run(capture_output=True, text=True)
    run_harness("mesh", [...])                      a script from harnesses/, returning the JSON it prints last

Inside a campaign stage the process is an AsyncFlow task of the stage's workflow (campaign/flow_bridge.py, reached
through FLOW): AsyncFlow starts it, and kills it with everything it started when the stage is stopped, the workflow
is cancelled or the time limit passes. The caller then gets stopper.Stopped. Anywhere else (tests, benchmarks,
live_view.py) it is a plain subprocess.run. Its CPU time is not measured: AuCaM charges a stage the cores it
claimed times the time it ran.
"""
import concurrent.futures
import contextvars
import json
import os
import subprocess
import sys
import pathlib

from core import stopper

HARNESS_DIR = pathlib.Path(__file__).parent.parent / "harnesses"
# the CPU threads the running launch claimed (set by exec_campaign); None outside a campaign: nothing is limited
THREADS = contextvars.ContextVar("cpu_threads", default=None)
# set on a stage's thread by exec_campaign: runs (cmd, limits, timeout_s) as a flow task, returns (code, out, err)
FLOW = contextvars.ContextVar("flow_run", default=None)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _limits(threads):
    """The environment variables that keep the maths libraries of a process to `threads` threads."""
    return {k: str(threads) for k in THREAD_VARS} if threads else {}


def _run_here(cmd, limits, timeout_s):
    """A plain subprocess: (returncode, stdout, stderr). Raises subprocess.TimeoutExpired after killing it."""
    p = subprocess.run(cmd, env={**os.environ, **limits}, capture_output=True, text=True, errors="replace",
                       timeout=timeout_s)
    return p.returncode, p.stdout, p.stderr


def with_flow(run, fn):
    """Call fn() with the subprocesses it starts going through `run` (a FlowBridge.run)."""
    token = FLOW.set(run)
    try:
        return fn()
    finally:
        FLOW.reset(token)


def run_process(cmd, *, role, timeout_s=None, threads=None):
    """Run cmd to the end and return a subprocess.CompletedProcess with text stdout and stderr.

    role: what it is, for messages. threads: the most CPU threads its maths libraries may use (None: what the launch
    claimed). Raises subprocess.TimeoutExpired after killing it at timeout_s, stopper.Stopped when the stage was
    stopped, and OSError when a plain subprocess cannot start (a flow task reports a command it cannot start as
    exit code 127)."""
    stopper.check()
    try:
        code, stdout, stderr = (FLOW.get() or _run_here)(cmd, _limits(threads or THREADS.get()), timeout_s)
    except concurrent.futures.CancelledError:
        raise stopper.Stopped(f"{role} was stopped") from None
    return subprocess.CompletedProcess(cmd, code, stdout, stderr)


def run_harness(name, args, timeout_s=60, book=True):
    """Run harnesses/<name>_harness.py. Returns {"ok": True, "data": ...} or {"ok": False, "error": ...}.
    book: unused, kept so that existing callers still work (CPU time is no longer measured)."""
    script = HARNESS_DIR / f"{name}_harness.py"
    try:
        p = run_process([sys.executable, str(script), *map(str, args)], role=name, timeout_s=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout_s}s"}
    if p.returncode != 0:
        return {"ok": False, "error": p.stderr.strip()[-1500:] or f"exit code {p.returncode}"}
    return {"ok": True, "data": json.loads(p.stdout.strip().splitlines()[-1])}
