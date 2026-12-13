"""Live spend of one stage launch: what exec_campaign reports to AuCaM while the stage is still running.

    m = Meter()
    rec = await asyncio.to_thread(m.run, stage_function, ...)    # the stage runs with m as its meter
    m.totals()       # {"local_tokens", "cpu_s", "gpu_s"} so far: finished work plus work still running

Two sources feed it:
  booked   every ledger row written on the stage's thread (ledger.write calls book_row): model calls, tool
           timings, and the measured CPU time of each finished subprocess. These are the same rows the stage
           record's spend is summed from, so the last live total and the record agree.
  live     readers registered by work that is still going (live()): a running subprocess's CPU time so far
           (from /proc), and the elapsed time of a model call or GPU solve that has not returned yet. When
           the work ends its reader is removed and its measured row is booked instead. Elapsed time is an
           upper bound, so a live total can be a little higher than the final one.

Outside a stage (pipeline.run_job, a script) there is no meter: booking and live readers do nothing.
Linux only (/proc).
"""
import contextlib
import contextvars
import os
import threading

CURRENT = contextvars.ContextVar("mech_llm_meter", default=None)
_TICK = os.sysconf("SC_CLK_TCK")
_LOCAL_TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens")


def current():
    """The meter of the stage running on this thread, or None."""
    return CURRENT.get()


class Meter:
    def __init__(self):
        self._lock = threading.Lock()
        self._booked = {"local_tokens": 0, "cpu_s": 0.0, "gpu_s": 0.0}
        self._live = {}          # key -> {"cpu_s": fn, "gpu_s": fn}, each fn returning seconds so far

    def run(self, fn, *args, **kwargs):
        """Call fn with this meter as the current one. Meant for asyncio.to_thread: the variable is set inside
        the worker thread's own copy of the context, so it is gone when fn returns."""
        CURRENT.set(self)
        return fn(*args, **kwargs)

    def book(self, row):
        """Add one ledger row: local model tokens, CPU seconds (cpu_core_s) and GPU seconds (gpu_s)."""
        with self._lock:
            if row.get("kind") == "llm" and row.get("placement") == "local":
                self._booked["local_tokens"] += sum(row.get(k) or 0 for k in _LOCAL_TOKEN_FIELDS)
            self._booked["cpu_s"] += row.get("cpu_core_s") or 0.0
            self._booked["gpu_s"] += row.get("gpu_s") or 0.0

    def live_totals(self):
        """What the work still running has used so far: the part of totals() that is not in the ledger yet."""
        with self._lock:
            readers = list(self._live.values())
        t = {"cpu_s": 0.0, "gpu_s": 0.0}
        for r in readers:
            for k, fn in r.items():
                try:
                    t[k] += fn()
                except Exception:            # a reading must never break the campaign
                    pass
        return t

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
    """Called by ledger.write for every row: books it on the current stage's meter, if there is one."""
    m = current()
    if m is not None:
        m.book(row)


@contextlib.contextmanager
def live(**readers):
    """Count work that is still running: live(cpu_s=fn) or live(gpu_s=fn), each fn returning seconds so far.
    Leave the block before writing the work's measured ledger row, so it is not counted twice."""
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
