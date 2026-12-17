"""Model calls inside a campaign, run as AuCaM workflows.

llm.complete() asks current() for a Broker. Outside a campaign there is none and the call goes straight to the
model. Inside one, the calling thread posts a Request and waits; the controller turns it into a `local_call` or
`cloud_call` workflow (take_new, in decide()), and that workflow makes the call (exec_campaign._run_call). So AuCaM
starts every model call, holds its budget while it runs and charges what it used.

Who waits on a call
  a design or setup stage   its thread runs under run_in(broker, launch, fn). The stage's own workflow claims no GPU
                            and is not charged for its calls. Its GPU-hour limit (value table) is shared by its
                            local calls: each may use what the earlier ones left
  the controller, the scheduler, the planner     their pool threads use through(broker, abandoned=...)

A waiting thread does not wait for ever: its request is failed when the campaign is over, when AuCaM cancels the
launch that asked, or when AuCaM will not start it (fail_stalled). A stage then gets stopper.Stopped (its record
says cancelled); the other callers get CallRefused, an ordinary error.
"""
import contextlib
import contextvars
import itertools
import threading
import time

from core import meter
from core import stopper

LOCAL_CALL, CLOUD_CALL = "local_call", "cloud_call"
CALL_CPU_HOURS = 0.01        # limit of one call's own CPU time (its thread only sends and reads)
CALL_GPU_HOURS = 0.1         # limit of a local call that no stage asked for
# A local call claims a GPU slot; a cloud call only waits on the network. Its sliver of a CPU fits the margin
# exec_campaign adds to the capacity, which stages (whole CPUs) can never use up.
CLOUD_CPUS = 0.01
RESOURCES = {LOCAL_CALL: {"gpus": 1}, CLOUD_CALL: {"cpus": CLOUD_CPUS}}
LIMITS = {LOCAL_CALL: {"cpu_hours": CALL_CPU_HOURS, "gpu_hours": CALL_GPU_HOURS},
          CLOUD_CALL: {"cpu_hours": CALL_CPU_HOURS}}
CLOUD_CALLS_AT_ONCE = 16     # only a guard: there are fewer threads than this that can ask at once
STALL_S = 5.0                # how long a call may wait, with nothing that could free budget, before it is failed
POLL_S = 0.2

# (broker, launch key or None, abandoned, ledger row or None)
_CURRENT = contextvars.ContextVar("mech_llm_calls", default=None)
_IDS = itertools.count(1)          # call ids, over every broker


class CallRefused(RuntimeError):
    """A model call of the controller, the scheduler or the planner that was not made, or was cut off."""


def current():
    """The broker of the campaign this thread works for, or None."""
    asked = _CURRENT.get()
    return None if asked is None else asked[0]


@contextlib.contextmanager
def through(broker, launch=None, abandoned=None, row=None):
    """Model calls made on this thread inside the block go to AuCaM through `broker`. launch: the stage launch
    that makes them. abandoned: returns True once nothing will read the reply. row: the ledger row of a call no
    stage asked for, (round, stage, design_id, launch_no)."""
    token = _CURRENT.set((broker, launch, abandoned, row))
    try:
        yield
    finally:
        _CURRENT.reset(token)


def run_in(broker, launch, fn):
    """Call fn (a stage) with its model calls going through `broker`."""
    with through(broker, launch):
        return fn()


def launch_spent():
    """(meter totals, number of calls) of the model calls the stage launch on this thread has made."""
    asked = _CURRENT.get()
    if asked is None or asked[1] is None:
        return meter.blank(), 0
    return asked[0].launch_spent(asked[1])


def stage_claims(claims):
    """What a stage's own workflow claims: its value-table claims without the GPU, which its model calls claim."""
    return {k: v for k, v in claims.items() if k != "gpus"} or {"cpus": 1}


def stage_limits(stage, limits):
    """The spending limit of a stage's own workflow. A solve keeps its GPU hours (the GPU solve runs inside it).
    The GPU hours of design and setup are their model calls', and are limited there."""
    return {k: v for k, v in limits.items() if k != "gpu_hours" or stage == "solve"} or {"cpu_hours": 1.0}


class Request:
    """One model call: asked by a waiting thread, made by a call workflow."""

    def __init__(self, call_id, kind, role, fn, launch, limit, switch, row):
        self.id, self.type, self.role, self.launch, self.limit = call_id, kind, role, launch, limit
        self.row = row                        # the ledger row it is filed under
        self.resources = dict(RESOURCES[kind])
        self.switch = switch                  # cuts this call off (stopper.py)
        self.meter = meter.Meter()            # what this call used: what its workflow reports to AuCaM
        self.reply = self.error = None
        self.why = None                       # why it was failed without waiting for a reply
        self.state = "new"                    # new, queued (handed to AuCaM), running, done
        self.since = time.monotonic()
        self.done = threading.Event()
        self.abandoned = threading.Event()    # nothing waits for the reply any more
        self._fn = fn
        self._context = contextvars.copy_context()      # the caller's context variables

    def run(self):
        """Make the call, on the call workflow's thread: in the caller's context, booked on this call's meter."""
        self._context.run(self._run)

    def _run(self):
        meter.CURRENT.set(self.meter)
        _CURRENT.set(None)
        cpu0 = time.thread_time()
        try:
            with self.switch.active():
                self.reply = self._fn()
        except BaseException as e:            # handed to the waiting thread: nothing crosses into asyncio
            self.error = e
        finally:
            self.meter.book({"cpu_core_s": time.thread_time() - cpu0})


class Broker:
    """The model calls of one campaign. Thread-safe: asked from worker threads, served on the event loop."""

    def __init__(self, switch, name=None):
        self.switch = switch                  # the campaign's stop switch
        self.name = name                      # the AuCaM campaign its call workflows belong to
        self._lock = threading.Lock()
        self._open = {}                       # id -> Request not yet done
        self._launches = {}                   # launch key -> {"limit", "used", "refused"}
        self._closed = None
        self._progress = time.monotonic()     # when a call or a stage last ended

    # ---- the stage launches ----
    def stage_started(self, launch, gpu_hours, row):
        with self._lock:
            self._launches[launch] = {"limit": gpu_hours, "used": 0.0, "refused": None, "row": row,
                                      "spent": meter.blank(), "calls": 0}

    def launch_spent(self, launch):
        with self._lock:
            state = self._launches.get(launch)
            return (meter.blank(), 0) if state is None else (dict(state["spent"]), state["calls"])

    def stage_ended(self, launch):
        with self._lock:
            self._launches.pop(launch, None)
            self._progress = time.monotonic()

    def refuse(self, launch, why):
        """No more calls from this launch. A call of it that is not running yet is failed."""
        with self._lock:
            state = self._launches.get(launch)
            if state is None:
                return
            state["refused"] = why
            for r in [r for r in self._open.values() if r.launch == launch and r.state != "running"]:
                self._fail(r, why)

    def close(self, why):
        """The campaign is over: no more calls, and nobody is left waiting."""
        with self._lock:
            self._closed = why
            for r in list(self._open.values()):
                self._fail(r, why)

    def _fail(self, r, why):                  # the lock is held
        r.why = why
        r.state = "done"
        self._open.pop(r.id, None)
        r.done.set()

    # ---- the asking thread ----
    def ask(self, placement, role, fn):
        """Have AuCaM run fn() as a call workflow and wait for it. Returns what fn returned, or raises what it
        raised. Called on the thread that asked (through)."""
        _, launch, abandoned, row = _CURRENT.get()
        kind = LOCAL_CALL if placement == "local" else CLOUD_CALL
        limit, req = dict(LIMITS[kind]), None
        with self._lock:
            refused = self._closed
            if launch is not None:
                state = self._launches.get(launch)
                if state is None:
                    refused = refused or "the launch is over"
                else:
                    row = state["row"]
                    refused = refused or state["refused"]
                    if not refused and kind == LOCAL_CALL and state["limit"]:
                        left = state["limit"] - state["used"]
                        if left > 1e-6:
                            limit["gpu_hours"] = left
                        else:
                            refused = f"the launch used up its {state['limit']:g} GPU-hour limit"
            if not refused:
                req = Request(next(_IDS), kind, role, fn, launch, limit, self.switch.child(), row)
                self._open[req.id] = req
        if req is None:
            self._refuse_caller(launch, refused)
        try:
            while not req.done.wait(POLL_S):
                stopper.check()
                if abandoned is not None and abandoned():
                    raise CallRefused("nothing waits for this call any more")
        except BaseException:
            self._abandon(req)
            raise
        if req.why:
            self._refuse_caller(launch, req.why)
        if isinstance(req.error, stopper.Stopped):       # cut off while it ran
            self._refuse_caller(launch, str(req.error))
        if req.error is not None:
            raise req.error
        return req.reply

    @staticmethod
    def _refuse_caller(launch, why):
        if launch is None:
            raise CallRefused(why)
        raise stopper.Stopped(why)

    def _abandon(self, req):
        with self._lock:
            req.abandoned.set()
            if req.state != "running":        # a running call stays listed until its workflow is done with it
                req.state = "done"
                self._open.pop(req.id, None)

    # ---- the controller and the call workflows ----
    def take_new(self):
        """The requests not yet handed to AuCaM."""
        with self._lock:
            new = [r for r in self._open.values() if r.state == "new"]
            for r in new:
                r.state, r.since = "queued", time.monotonic()
        return new

    def start(self, call_id):
        """The request a call workflow was launched for, now running; None if nothing waits for it any more."""
        with self._lock:
            r = self._open.get(call_id)
            if r is None or r.state != "queued":
                return None
            r.state = "running"
            return r

    def finish(self, req, why=None):
        """The call workflow is done with req: count its GPU time against its launch and wake the caller."""
        with self._lock:
            state = self._launches.get(req.launch)
            if state is not None:
                used = req.meter.totals()
                state["used"] += used["gpu_s"] / 3600
                state["calls"] += 1
                for k, v in used.items():
                    state["spent"][k] += v
            req.why = req.why or why
            req.state = "done"
            self._open.pop(req.id, None)
            self._progress = time.monotonic()
        req.switch.close()
        req.done.set()

    def fail_stalled(self, after_s=STALL_S):
        """AuCaM starts a call as soon as it fits. If one has waited after_s seconds while no call runs and every
        running stage is itself waiting on a call, nothing can free what it needs: fail it. Returns it, or None."""
        with self._lock:
            reqs = list(self._open.values())
            if any(r.state == "running" for r in reqs):
                return None
            waiting = {r.launch for r in reqs}
            if any(k not in waiting for k in self._launches):
                return None
            queued = [r for r in reqs if r.state == "queued"]
            if not queued:
                return None
            r = min(queued, key=lambda r: r.since)
            if time.monotonic() - max(r.since, self._progress) < after_s:
                return None
            why = "AuCaM did not start the model call: not enough of the budget is left for it"
            state = self._launches.get(r.launch)
            if state is not None:
                state["refused"] = why
            self._fail(r, why)
            return r
