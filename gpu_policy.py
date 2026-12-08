# gpu_policy.py
"""AuCaM's scheduling policies for this pipeline: what to launch now.

LLMStartPolicy (--mode llm with controller.llm_control): the controller LLM picks which queued
launches start, from the live GPU reading. No memory rule overrides it.

GpuUsagePolicy (every other mode): it is first-in-first-out under the same caps as before, except that a solve starts only when the
card has memory for it. One solve may always start, so the queue cannot stall. parallel.solve in
the value table is the ceiling; CPU cores and spending limits are still AuCaM's own checks.
"""
import concurrent.futures, json, os, time

from aucam.scheduler import FIFOSchedulingPolicy

import controller_llm as C
import gpu_solver
import ledger
import llm

MODEL_STAGES = ("design", "setup")


class GpuUsagePolicy(FIFOSchedulingPolicy):
    def select(self, candidates, ctx):
        picked = super().select(candidates, ctx)
        if not gpu_solver.use_gpu() or not any(r.workflow_type == "solve" for r in picked):
            return picked
        running = ctx.running_by_type.get("solve", 0)
        models_wanted = (any(ctx.running_by_type.get(s) for s in MODEL_STAGES)
                         or any(r.workflow_type in MODEL_STAGES for r in candidates))
        room = gpu_solver.solves_that_fit(running, models_wanted) or 0
        if running == 0:
            room = max(room, 1)
        out = []
        for req in picked:
            if req.workflow_type == "solve":
                if room <= 0:
                    continue
                room -= 1
            out.append(req)
        return out


RECHECK_S = 15        # ask again this often while launches wait and nothing has changed
STALL_AFTER = 3       # "start nothing" answers in a row, with nothing running, before one is started anyway


def launch_key(req):
    return f"{req.context['design_id']}/{req.workflow_type}/{req.context.get('launch_no', 1)}"


class LLMStartPolicy(FIFOSchedulingPolicy):
    """The controller LLM says which queued launches start. The call runs on its own thread; until it
    answers, nothing new starts. Every answer is logged to <workdir>/schedule.jsonl.

    Code steps in only where there is no decision to take or no answer: a cancelled design's launch
    starts so that it can end; and with nothing running, one launch starts if the model cannot be
    asked, fails, or says to wait STALL_AFTER times in a row (otherwise the campaign would hang)."""

    def __init__(self, controller):
        self.c = controller
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="scheduler")
        self.approved = set()
        self.call = None                   # (future, snapshot, started)
        self.asked = (None, 0.0)           # (what was asked about, when)
        self.empty = 0

    def select(self, candidates, ctx):
        waiting = {launch_key(r): r for r in candidates}
        for k, r in waiting.items():
            if self.c.ended or (self.c.board is not None and self.c.board.reason(r.context["design_id"])):
                self.approved.add(k)
        self._collect(waiting, ctx)
        start = [r for k, r in waiting.items() if k in self.approved]
        if start:
            return start
        if self.call is None and waiting:
            state = (frozenset(waiting), tuple(sorted(ctx.running_by_type.items())))
            if state != self.asked[0] or time.time() - self.asked[1] >= RECHECK_S:
                self.asked = (state, time.time())
                self._ask(waiting, ctx)
        return [r for k, r in waiting.items() if k in self.approved]

    def _ask(self, waiting, ctx):
        if not self.c._budget_left():
            return self._without_llm(waiting, ctx, "no budget for another model call")
        snap = self._snapshot(waiting)
        self.call = (self.pool.submit(self._worker, snap), snap, time.time())

    def _worker(self, snap):
        with ledger.tags(run_id=self.c.campaign_name, stage="controller"):
            return llm.complete(
                "controller", [{"role": "system", "content": C.SCHEDULE_PROMPT},
                               {"role": "user", "content": C.snapshot_text("schedule", snap)}],
                profile=self.c.settings.profile, schema=C.ScheduleIn, timeout_s=self.c.cfg["decide_timeout_s"])

    def _snapshot(self, waiting):
        rows = []
        for k, r in waiting.items():
            st = self.c.designs.get(r.context["design_id"])
            row = {"id": k, "stage": r.workflow_type,
                   "waiting_s": round(time.time() - r.context.get("requested_at", time.time()))}
            if r.workflow_type == "solve":
                s = r.context["settings"]
                row.update(fidelity=s["fidelity"], max_nodes=s["max_nodes"], solver_threads=s["solver_threads"],
                           last_mesh_of_this_design=st.best_solve.mesh if st and st.best_solve else None)
            rows.append(row)
        running = [{"design_id": d, "stage": st.inflight} for d, st in self.c.designs.items()
                   if st.inflight and f"{d}/{st.inflight}/{st.launches[st.inflight]}" not in waiting]
        return {"decision_point": "schedule", "waiting": rows, "running": running,
                "gpu": gpu_solver.gpu_reading() if gpu_solver.use_gpu() else None, "cpu_cores": os.cpu_count(),
                "local_model_requests_at_once": self.c.table["capacity"].get("gpus"),
                "launch_limits": self.c.table["limits"], "budget": self.c._budget()}

    def _collect(self, waiting, ctx):
        if self.call is None:
            return
        future, snap, t0 = self.call
        if not future.done():
            if time.time() - t0 <= self.c.cfg["decide_timeout_s"]:
                return
            self.call = None
            return self._without_llm(waiting, ctx, "no answer in time", snap)
        self.call = None
        try:
            answer = C.ScheduleIn.model_validate(C._load_obj(future.result().text))
        except Exception as e:                 # an API error, a refusal, an unreadable answer
            return self._without_llm(waiting, ctx, f"{type(e).__name__}: {e}"[:300], snap)
        start = [k for k in answer.start if k in waiting]
        idle = not start and not sum(ctx.running_by_type.values())
        self.empty = self.empty + 1 if idle else 0
        if self.empty >= STALL_AFTER:
            self.empty = 0
            return self._without_llm(waiting, ctx, f"nothing running and told to wait {STALL_AFTER} times", snap)
        self.approved.update(start)
        self._record(snap, start, answer.why, None)

    def _without_llm(self, waiting, ctx, error, snap=None):
        start = [] if sum(ctx.running_by_type.values()) else list(waiting)[:1]
        self.approved.update(start)
        self._record(snap, start, "", error)

    def _record(self, snap, start, why, error):
        with open(self.c.workdir / "schedule.jsonl", "a") as f:
            f.write(json.dumps({"ts": round(time.time(), 3), "start": start, "why": why, "error": error,
                                "snapshot": snap}, default=str) + "\n")
        what = "start " + ", ".join(start) if start else "wait"
        self.c._event(f"LLM: {what} ({why})" if error is None else f"no scheduling answer ({error}): {what}")
