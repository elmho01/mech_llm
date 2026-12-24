"""Counts what a model call or a stage launch uses: tokens, dollars, CPU and GPU seconds.

    m = Meter()
    m.run(stage_function, ...)       runs the stage with m as its meter
    m.totals()                       what it used so far, work still running included

Finished work is added with book_row(). A local model call that is still running counts with its elapsed time (live()),
which is an upper bound, until its measured time replaces it.
"""
import contextlib
import contextvars
import threading

CURRENT = contextvars.ContextVar("mech_llm_meter", default=None)
_INPUT_FIELDS = ("input_tokens", "cache_write_tokens", "cache_read_tokens")
FIELDS = ("local_tokens", "cloud_tokens", "usd", "cpu_s", "gpu_s", "input_tokens", "output_tokens", "calls")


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
                self._booked["calls"] += 1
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
    """Count work that is still running: live(gpu_s=fn), fn returning seconds so far.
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
