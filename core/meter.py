"""Live spend of one stage launch or one model call: what exec_campaign reports to AuCaM while it is running.

    m = Meter()
    rec = await asyncio.to_thread(m.run, stage_function, ...)    # the stage runs with m as its meter
    m.totals()       # {"local_tokens", "cloud_tokens", "usd", "cpu_s", "gpu_s", "input_tokens",
                     #  "output_tokens"}: finished plus still running

A meter only measures: what it reads is reported to AuCaM, and AuCaM's ledger (ledger.py shows it) is the only
record of spend. Two sources feed it:
  booked   book_row(), called on the stage's thread for finished work: a model call (llm.py), a subprocess's
           measured CPU time (runner.run_measured), a GPU solve's time (sim_job.py) and the thread's own CPU time.
  live     readers registered by work that is still going (live()): a running subprocess's CPU time so far
           (from /proc), and the elapsed time of a model call or GPU solve that has not returned yet. When
           the work ends its reader is removed and its measured figure is booked instead. Elapsed time is an
           upper bound, so a live total can be a little higher than the final one.

Inside a campaign every model call is its own AuCaM workflow with its own meter (calls.py), so a stage's meter holds
its tools and subprocesses only, and the stage is not charged for the calls it asked for.

Outside a campaign (pipeline.run_job, a script) there is no meter: booking and live readers do nothing.
Linux only (/proc).
"""
import contextlib
import contextvars
import os
import threading

CURRENT = contextvars.ContextVar("mech_llm_meter", default=None)
_TICK = os.sysconf("SC_CLK_TCK")
_INPUT_FIELDS = ("input_tokens", "cache_write_tokens", "cache_read_tokens")
FIELDS = ("local_tokens", "cloud_tokens", "usd", "cpu_s", "gpu_s", "input_tokens", "output_tokens")


def blank():
    """A meter's totals before anything was used."""
    return {k: 0.0 if k in ("usd", "cpu_s", "gpu_s") else 0 for k in FIELDS}


def current():
    """The meter of the stage or model call running on this thread, or None."""
    return CURRENT.get()


class Meter:
    def __init__(self):
        self._lock = threading.Lock()
        self._booked = blank()
        self._live = {}          # key -> {"cpu_s": fn, "gpu_s": fn}, each fn returning seconds so far

    def run(self, fn, *args, **kwargs):
        """Call fn with this meter as the current one. Meant for asyncio.to_thread: the variable is set inside
        the worker thread's own copy of the context, so it is gone when fn returns."""
        CURRENT.set(self)
        return fn(*args, **kwargs)

    def book(self, row):
        """Add finished work: model tokens (kind "llm"), cloud dollars (usd), CPU seconds (cpu_core_s) and GPU
        seconds (gpu_s)."""
        with self._lock:
            if row.get("kind") == "llm":
                taken = sum(row.get(k) or 0 for k in _INPUT_FIELDS)
                given = row.get("output_tokens") or 0
                self._booked["local_tokens" if row.get("placement") == "local" else "cloud_tokens"] += taken + given
                self._booked["input_tokens"] += taken
                self._booked["output_tokens"] += given
            self._booked["usd"] += row.get("usd") or 0.0
            self._booked["cpu_s"] += row.get("cpu_core_s") or 0.0
            self._booked["gpu_s"] += row.get("gpu_s") or 0.0

    def totals(self):
        """Booked spend plus what the work still running has used so far."""
        with self._lock:
            t = dict(self._booked)
            readers = list(self._live.values())
        for r in readers:
            for k, fn in r.items():
                try:
                    t[k] += fn()
                except Exception:            # a reading must never break the report
                    pass
        return t


def book_row(row):
    """Book finished work on the current stage's or call's meter, if there is one (Meter.book)."""
    m = current()
    if m is not None:
        m.book(row)


@contextlib.contextmanager
def live(**readers):
    """Count work that is still running: live(cpu_s=fn) or live(gpu_s=fn), each fn returning seconds so far.
    Leave the block before booking the work's measured figure, so it is not counted twice."""
    m = current()
    if m is None:
        yield
        return
    key = object()
    with m._lock:
        m._live[key] = readers
    try:
        yield
    finally:
        with m._lock:
            m._live.pop(key, None)


def process_cpu_s(pid):
    """CPU seconds (user + system, all threads, plus children it has collected) of a running process, from
    /proc/<pid>/stat. 0.0 when it cannot be read."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            stat = f.read()
        fields = stat[stat.rindex(")") + 2:].split()     # fields[0] is field 3 of proc(5)
        return sum(int(x) for x in fields[11:15]) / _TICK  # utime, stime, cutime, cstime
    except (OSError, ValueError, IndexError):
        return 0.0
