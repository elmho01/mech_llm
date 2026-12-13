"""Stops what a campaign still has running, a grace period after the campaign or round is ended.

The controller arms a Switch when it ends a campaign (value_table.json rounds.stop_grace_s, in seconds). Work that
finishes within that time is kept. After it, every subprocess (CAD, mesh, CalculiX, GPU solve) and every local
model call of a stage, or of the planner's variant thread, is killed or cut off, and no new one starts. A cloud call
already sent is left to answer.

The switch reaches the code that starts the work through a context variable: it is set on the threads that run
campaign work, so model calls between rounds are never affected.
"""
import contextlib
import contextvars
import threading

CURRENT = contextvars.ContextVar("mech_llm_switch", default=None)


class Stopped(BaseException):
    """Work was cut off. Not an Exception, so that the `except Exception` handlers that retry or carry on after a
    failure do not swallow it."""


class Switch:
    def __init__(self):
        self._lock = threading.Lock()
        self._stoppers = {}          # key -> function that ends one piece of running work
        self._timer = None
        self.busy = 0                # stage threads still running
        self.why = None
        self.fired = False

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
        """Call fn (a stage) under this switch, counted in `busy` while it runs."""
        with self._lock:
            self.busy += 1
        try:
            with self.active():
                return fn(*args, **kwargs)
        finally:
            with self._lock:
                self.busy -= 1


def _quietly(stop):
    try:
        stop()
    except OSError:                  # it ended by itself
        pass


def check():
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
