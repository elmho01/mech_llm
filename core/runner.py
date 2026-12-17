"""Runs subprocesses and books their measured CPU time.

    run_measured(cmd, role="cad", timeout_s=300)     like subprocess.run(capture_output=True, text=True)
    run_harness("mesh", [...])                       a script from harnesses/, returning the JSON it prints last

A process of a campaign stage is killed when the stage is stopped (stopper.py): its CPU time is still booked, and
the caller gets stopper.Stopped.

Every process started here is charged what it really used: its CPU time (user + system, all of its threads),
taken from the kernel when it exits (os.wait4), not wall time x cores. While it runs, the stage's live meter
reads its CPU time so far from /proc, so AuCaM sees a long solve's spend before it ends (meter.py).
"""
import contextvars
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import time

from core import meter
from core import stopper

HARNESS_DIR = pathlib.Path(__file__).parent.parent / "harnesses"
# the CPU threads the running launch claimed (set by exec_campaign); None outside a campaign: nothing is limited
THREADS = contextvars.ContextVar("cpu_threads", default=None)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _limited(env, threads):
    """env (None: this process's) with the thread counts of the maths libraries set to `threads`."""
    if not threads:
        return env
    return {**(os.environ if env is None else env), **{k: str(threads) for k in THREAD_VARS}}


def _reap(pid, block):
    """(exit status, CPU seconds) of a child, or None while it runs (block=False)."""
    done, status, usage = os.wait4(pid, 0 if block else os.WNOHANG)
    if not done:
        return None
    return status, usage.ru_utime + usage.ru_stime


def _wait(p, timeout_s, t0):
    """Wait for p, killing it at the time limit. Returns (exit status, CPU seconds, timed out).
    Anything that interrupts the wait kills the child first, so it is never left running."""
    delay = 0.005
    try:
        while True:
            got = _reap(p.pid, block=False)
            if got:
                return (*got, False)
            if timeout_s is not None and time.perf_counter() - t0 > timeout_s:
                p.kill()
                return (*_reap(p.pid, block=True), True)
            time.sleep(delay)
            delay = min(2 * delay, 0.1)
    except ChildProcessError:            # something else collected it: the exit status and CPU time are lost
        return None, meter.process_cpu_s(p.pid), False
    except BaseException:
        p.kill()
        _reap(p.pid, block=True)
        raise


def run_measured(cmd, *, role, timeout_s=None, cwd=None, env=None, on_start=None, gpu_live=False, book=True,
                 threads=None):
    """Run cmd to the end and return a subprocess.CompletedProcess with text stdout and stderr.

    role: what it is, for messages. book=False: its CPU time is not counted. on_start(pid): called once it has started.
    threads: the most CPU threads its maths libraries may use (None: what the launch claimed).
    gpu_live: while it runs, count its elapsed time as GPU time on the live meter (the GPU solver; its
    measured GPU time is booked by the caller afterwards).
    Raises subprocess.TimeoutExpired after killing it at timeout_s, and OSError when it cannot start, like
    subprocess.run. Its CPU time is booked on a time-out too."""
    stopper.check()
    env = _limited(env, threads or THREADS.get())
    t0 = time.perf_counter()
    killed = []
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        # files, not pipes: a child that writes a lot can never block on a full pipe while we poll it
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=out, stderr=err)
        if on_start:
            on_start(p.pid)
        def kill():                      # by pid: Popen.kill would collect the exit status that _wait reads
            killed.append(True)
            os.kill(p.pid, signal.SIGKILL)

        readers = {"cpu_s": lambda: meter.process_cpu_s(p.pid)}
        if gpu_live:
            readers["gpu_s"] = lambda: time.perf_counter() - t0
        with meter.live(**readers), stopper.stoppable(kill):
            status, cpu_s, timed_out = _wait(p, timeout_s, t0)
        p.returncode = -1 if status is None else os.waitstatus_to_exitcode(status)
        if book:
            meter.book_row({"cpu_core_s": cpu_s})
        out.seek(0)
        err.seek(0)
        stdout = out.read().decode(errors="replace")
        stderr = err.read().decode(errors="replace")
    if killed and p.returncode != 0:
        raise stopper.Stopped(f"{role} was stopped")
    if timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout_s, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(cmd, p.returncode, stdout, stderr)


def run_harness(name, args, timeout_s=60, book=True):
    """Run harnesses/<name>_harness.py. Returns {"ok": True, "data": ...} or {"ok": False, "error": ...}.
    book=False: do not count its CPU time (a viewer outside any campaign)."""
    script = HARNESS_DIR / f"{name}_harness.py"
    try:
        p = run_measured([sys.executable, str(script), *map(str, args)], role=name, timeout_s=timeout_s,
                         book=book)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout_s}s"}
    if p.returncode != 0:
        return {"ok": False, "error": p.stderr.strip()[-1500:] or f"exit code {p.returncode}"}
    return {"ok": True, "data": json.loads(p.stdout.strip().splitlines()[-1])}
