"""Which queued launch AuCaM starts next.

Every mode except `llm` uses AuCaM's own FIFOSchedulingPolicy, so there is nothing here for them: how many launches
of a stage run at once is that stage's max_running, and how many model stages run at once is the GPUs the stages
claim (exec_campaign.build_spec).

Mode `llm` (launch_scheduler `llm` in settings/modes.csv) lets the controller model choose which waiting launches
start, putting designs close to the limits ahead of new ones. AuCaM runs `refresh()` in the background once per
policy cycle, so the model call never blocks a poll, and `select()` starts what the model approved. Code steps in
in three places only:
  - a launch of a design that was cancelled or whose campaign ended starts, so that its stage can end;
  - a solve the model saw and did not list starts anyway (a finished design should not wait for a new one);
  - when the model has answered, or could not (no budget, error, too slow), nothing is approved and nothing runs,
    the oldest waiting launch starts, so the campaign cannot stand still.
Every answer is logged to <workdir>/schedule.jsonl.
"""
import asyncio
import json
import time

from aucam.scheduler import FIFOSchedulingPolicy

from campaign import calls
from controller import controller_llm as C
from controller import controller_prompts as P
from core import checks
from core import llm
from core import scoring
from core.value_table import cpu_threads, local_model_limit

MODEL_STAGES = ("design", "setup")
STAGES = MODEL_STAGES + ("solve",)
RECHECK_S = checks.load("scheduler")["recheck_s"]     # ask again this often while launches wait and nothing changed


def launch_key(req):
    return f"{req.context['design_id']}/{req.workflow_type}/{req.context.get('launch_no', 1)}"


def closest_result(controller, design_id):
    """How far this design, or else the one it fixes, was from the limits at its last good solve.
    worst_miss_pct 0: every limit met. None: nothing solved yet."""
    st = controller.designs.get(design_id)
    parent = controller.designs.get(st.parent) if st is not None and st.parent else None
    for owner in (st, parent):
        if owner is None or owner.best_solve is None:
            continue
        best = owner.best_solve
        report = scoring.check((best.result or {}).get("metrics") or {}, controller.limits, best.fidelity)
        misses = [100 * c["excess"] / (abs(c["limit"]) or 1.0) for c in report["limits"]
                  if c["value"] is not None and not c["ok"]]
        return {"of": owner.job.design_id, "fidelity": best.fidelity, "worst_miss_pct": round(max(misses, default=0.0), 1)}
    return None


def closest_first(keys, controller, waiting):
    """Launch keys ordered by how close their design is to the limits; unsolved ones last, in order."""
    def miss(k):
        near = closest_result(controller, waiting[k].context["design_id"])
        return near["worst_miss_pct"] if near else float("inf")
    return sorted(keys, key=miss)


class LLMStartPolicy(FIFOSchedulingPolicy):
    """The controller model says which queued launches start. See the module docstring."""

    def __init__(self, controller):
        self.c = controller
        self.refresh_timeout_s = controller.cfg["decide_timeout_s"] + 15
        self.approved = set()              # launch keys the model (or a guard) approved
        self.asked = (None, 0.0)           # (what was asked about, when)
        self.settled = False               # a refresh ended since the last start by the stuck rule

    # ---- AuCaM asks which waiting launches start ----
    def select(self, candidates, ctx):
        if self.c.holding():                 # paused: nothing starts until you resume
            return []
        waiting = {launch_key(r): r for r in candidates}
        self.approved |= {k for k, r in waiting.items() if self.c.cancel_reason(r.context["design_id"])}
        if self.settled and waiting and not self.approved.intersection(waiting) and not self._running(ctx):
            oldest = min(waiting, key=lambda k: waiting[k].context.get("requested_at", 0))
            self.approved.add(oldest)
            self.settled = False
        return [r for k, r in waiting.items() if k in self.approved]

    # ---- the model's answer, made in the background ----
    async def refresh(self, ctx, queued, obs):
        # queued also holds the model calls (calls.py): they are no stage launch and have no design
        launches = ((launch_key(r), r) for r in queued if r.workflow_type in STAGES)
        waiting = {k: r for k, r in launches if k not in self.approved}
        snap = None
        try:
            if waiting and self._worth_asking(waiting, ctx):
                self.settled = False       # the model is being asked: select() waits for the answer
                snap = self._snapshot(waiting, ctx)
                reply = await asyncio.to_thread(self._ask, snap)
                self._apply(C.ScheduleIn.model_validate(C._load_obj(reply.text)), waiting, ctx, snap)
        except Exception as e:             # an API error, a refusal, an unreadable answer, no budget
            self._record(snap, [], "", f"{type(e).__name__}: {e}"[:300])
        finally:
            self.settled = True            # also when AuCaM cancelled a refresh that took too long

    def _worth_asking(self, waiting, ctx):
        """Ask when something could start (a model place is free, or a solve waits) and the picture changed or
        RECHECK_S passed. Never without budget for the call."""
        if self.c.holding() or not self.c.costs.has_room():
            return False                   # paused, or no budget for the call (the stuck rule in select() takes over)
        if self._model_slots(ctx) <= 0 and not any(r.workflow_type == "solve" for r in waiting.values()):
            return False
        state = (frozenset(waiting), tuple(ctx.running_by_type.get(s, 0) for s in STAGES))
        if state == self.asked[0] and time.time() - self.asked[1] < RECHECK_S:
            return False
        self.asked = (state, time.time())
        return True

    def _ask(self, snap):
        """The model call, on a worker thread. It runs as an AuCaM workflow (calls.py)."""
        with calls.through(self.c.broker, abandoned=lambda: self.c.ended, row=(self.c.round_no, "controller", "", 0)):
            return llm.complete(
                "controller", [{"role": "system", "content": P.SCHEDULE_PROMPT_PREPARED
                                if self.c.rules.setup_prepares else P.SCHEDULE_PROMPT},
                               {"role": "user", "content": C.snapshot_text("schedule", snap)}],
                profile=self.c.settings.profile, schema=C.ScheduleIn, timeout_s=self.c.cfg["decide_timeout_s"])

    def _apply(self, answer, waiting, ctx, snap):
        """Approve what the model listed (design and setup only while a model place is free), then the solves it
        saw and left waiting."""
        free, start, over = self._model_slots(ctx), [], []
        for k in dict.fromkeys(answer.start):          # in the model's own order
            if k not in waiting:
                continue
            if waiting[k].workflow_type in MODEL_STAGES:
                if free <= 0:
                    over.append(k)                     # asked again when a place frees
                    continue
                free -= 1
            start.append(k)
        seen = {row["id"] for row in snap["waiting"]}
        left = closest_first([k for k, r in waiting.items() if r.workflow_type == "solve" and k in seen
                              and k not in start], self.c, waiting)
        why = (answer.why + (f" [held by the local model limit: {', '.join(over)}]" if over else "")
               + (f" [not left queued: {', '.join(left)}]" if left else ""))
        self.approved.update(start + left)
        self._record(snap, start + left, why, None)

    # ---- what the model is shown ----
    def _snapshot(self, waiting, ctx):
        rows = []
        for k, r in waiting.items():
            row = {"id": k, "stage": r.workflow_type,
                   "waiting_s": round(time.time() - r.context.get("requested_at", time.time())),
                   "closest_result": closest_result(self.c, r.context["design_id"])}
            if r.workflow_type == "solve":
                s, st = r.context["settings"], self.c.designs.get(r.context["design_id"])
                if not s.get("setup_prepares"):
                    row["fidelity"] = s["fidelity"]
                row.update(solver_threads=s["solver_threads"], timeout_s=s["timeout_s"],
                           last_mesh_of_this_design=st.best_solve.mesh if st and st.best_solve else None)
            rows.append(row)
        running = [{"design_id": d, "stage": st.inflight} for d, st in self.c.designs.items()
                   if st.inflight and f"{d}/{st.inflight}/{st.launches[st.inflight]}" not in waiting]
        return {"decision_point": "schedule", "waiting": rows, "running": running, "cpu_cores": cpu_threads(self.c.table),
                "local_model_limit": local_model_limit(self.c.table),
                "launch_limits": self.c.table["limits"], "budget": self.c._budget()}

    def _running(self, ctx):
        return sum(ctx.running_by_type.get(s, 0) for s in STAGES)

    def _model_slots(self, ctx):
        """How many more design or setup launches the limit on the local model allows."""
        busy = sum(ctx.running_by_type.get(s, 0) for s in MODEL_STAGES)
        return max(0, local_model_limit(self.c.table) - busy)

    def _record(self, snap, start, why, error):
        with open(self.c.workdir / "schedule.jsonl", "a") as f:
            f.write(json.dumps({"ts": round(time.time(), 3), "start": start, "why": why, "error": error,
                                "snapshot": snap}, default=str) + "\n")
        what = "start " + ", ".join(start) if start else "wait"
        self.c._event(f"LLM: {what} ({why})" if error is None else f"no scheduling answer ({error}): {what}")
