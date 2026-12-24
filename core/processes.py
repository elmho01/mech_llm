"""Starts the separate programs of a run (harnesses/), and stops what is still running when a campaign ends.

    run_harness("mesh", [...])       run harnesses/mesh_harness.py and return the JSON it prints last
    run_process(cmd, role="solve")   like subprocess.run(capture_output=True, text=True)
    Switch                           stops everything started under it: programs and local model calls
    Stopped                          raised in the code that was waiting on something that was stopped

Inside a campaign a program is an AsyncFlow task of its stage's workflow (campaign/flow_bridge.py, through FLOW), so
cancelling the stage kills it and everything it started. Anywhere else it is a plain subprocess.

The switch of a campaign, and THREADS and FLOW, reach the working threads through context variables, so model calls
between rounds are never affected by them.
"""
import concurrent.futures
import contextlib
import contextvars
import json
import os
import pathlib
import subprocess
import sys
import threading

HARNESS_DIR = pathlib.Path(__file__).parent.parent / "harnesses"
CURRENT = contextvars.ContextVar("mech_llm_switch", default=None)
THREADS = contextvars.ContextVar("cpu_threads", default=None)      # CPU threads the running launch claimed; None: no limit
FLOW = contextvars.ContextVar("flow_run", default=None)            # runs (cmd, limits, timeout_s) as a flow task
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


# ---------------- stopping ----------------
class Stopped(BaseException):
    """Work was cut off. Not an Exception, so that the `except Exception` handlers that retry or carry on after a
    failure do not swallow it."""


class Switch:
    def __init__(self, parent=None):
        self.parent = parent
        self._lock = threading.Lock()
        self._stoppers = {}          # key -> function that ends one piece of running work
        self._timer = None
        self.busy = 0                # stage threads still running
        self.why = None
        self.fired = False

    def child(self):
        """A switch for one launch or call: it fires when this one does, and can also be fired by itself."""
        sub = Switch(self)
        with self._lock:
            self._stoppers[sub] = lambda: sub.stop_now(self.why)
            fired = self.fired
        if fired:
            sub.stop_now(self.why)
        return sub

    def close(self):
        """The work of a child switch is over: its parent lets go of it."""
        if self.parent is not None:
            with self.parent._lock:
                self.parent._stoppers.pop(self, None)

    def arm(self, why, grace_s):
        """Stop everything in grace_s seconds. The first call counts."""
        with self._lock:
            if self.why is not None:
                return
            self.why = why
            if grace_s > 0:
                self._timer = threading.Timer(grace_s, self.stop_now)
                self._timer.daemon = True
                self._timer.start()
                return
        self.stop_now()

    def stop_now(self, why=None):
        with self._lock:
            self.why = self.why or why or "stopped"
            self.fired = True
            if self._timer is not None:
                self._timer.cancel()
            stoppers = list(self._stoppers.values())
        for stop in stoppers:
            _quietly(stop)

    @contextlib.contextmanager
    def active(self):
        """Work started on this thread inside the block can be stopped by this switch."""
        token = CURRENT.set(self)
        try:
            yield
        finally:
            CURRENT.reset(token)

    def run(self, fn, *args, **kwargs):
        """Call fn (a stage) under this switch, counted in `busy` (its parent's too) while it runs."""
        counted = [s for s in (self, self.parent) if s is not None]
        for s in counted:
            with s._lock:
                s.busy += 1
        try:
            with self.active():
                return fn(*args, **kwargs)
        finally:
            for s in counted:
                with s._lock:
                    s.busy -= 1
            self.close()


def _quietly(stop):
    try:
        stop()
    except OSError:                  # it ended by itself
        pass


def check_stopped():
    """Raise Stopped when this thread's work has been stopped. Called before starting anything."""
    switch = CURRENT.get()
    if switch is not None and switch.fired:
        raise Stopped(switch.why)


@contextlib.contextmanager
def stoppable(stop):
    """While the block runs, stop() ends what it is waiting on. Called at once if the switch has already fired."""
    switch = CURRENT.get()
    if switch is None:
        yield
        return
    key = object()
    with switch._lock:
        switch._stoppers[key] = stop
        fired = switch.fired
    if fired:
        _quietly(stop)
    try:
        yield
    finally:
        with switch._lock:
            switch._stoppers.pop(key, None)


# ---------------- starting programs ----------------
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
    claimed). Raises subprocess.TimeoutExpired after killing it at timeout_s, Stopped when the stage was
    stopped, and OSError when a plain subprocess cannot start (a flow task reports a command it cannot start as
    exit code 127)."""
    check_stopped()
    try:
        code, stdout, stderr = (FLOW.get() or _run_here)(cmd, _limits(threads or THREADS.get()), timeout_s)
    except concurrent.futures.CancelledError:
        raise Stopped(f"{role} was stopped") from None
    return subprocess.CompletedProcess(cmd, code, stdout, stderr)


def run_harness(name, args, timeout_s=60):
    """Run harnesses/<name>_harness.py. Returns {"ok": True, "data": ...} or {"ok": False, "error": ...}."""
    script = HARNESS_DIR / f"{name}_harness.py"
    try:
        p = run_process([sys.executable, str(script), *map(str, args)], role=name, timeout_s=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout_s}s"}
    if p.returncode != 0:
        return {"ok": False, "error": p.stderr.strip()[-1500:] or f"exit code {p.returncode}"}
    return {"ok": True, "data": json.loads(p.stdout.strip().splitlines()[-1])}
