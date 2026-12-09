# gpu_policy.py
"""AuCaM's scheduling policies for this pipeline: what to launch now.

In every mode a solve does not stay queued: it runs on the GPU if the card has memory for it, else
on the CPU (place_solves). The local model's memory is never counted as free.
A mesh too large for CalculiX goes to the GPU after meshing, whatever was picked here (sim_job.py).

LLMStartPolicy (--mode llm with controller.llm_control): the controller LLM picks which queued
launches start and what the GPU does, from its live reading, putting solutions close to the limits
ahead of new designs; it may send a solve to the CPU (CalculiX). One more limit is fixed: design and setup launches, which use the local model, run at most capacity.gpus (2)
at a time.

GpuUsagePolicy (every other mode): first-in-first-out under the same caps as before.
parallel.solve in the value table is the ceiling; CPU cores and spending limits are still AuCaM's
own checks.
"""
import concurrent.futures, json, os, time

from aucam.scheduler import FIFOSchedulingPolicy

import controller_llm as C
import gpu_solver
import ledger
import llm

MODEL_STAGES = ("design", "setup")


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
        report = C.limit_report((best.result or {}).get("metrics") or {}, controller.limits, best.fidelity)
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


def place_solves(keys, controller, ctx, models_wanted):
    """(GPU, CPU): where waiting solves start so that none stays queued. They go on the GPU while the
    card has memory for them, in the order given, and the rest to the CPU (CalculiX).
    models_wanted: keeps the local model's memory free when it is not loaded yet."""
    if not keys or not gpu_solver.use_gpu():          # without the GPU every solve is CalculiX anyway
        return list(keys), []
    on_cpu = sum(1 for d, st in controller.designs.items()
                 if st.inflight == "solve" and f"{d}/solve/{st.launches['solve']}" in controller.on_cpu)
    on_gpu = max(0, ctx.running_by_type.get("solve", 0) - on_cpu)
    room = gpu_solver.solves_that_fit(on_gpu, models_wanted)
    if room is None:                                  # no reading: one at a time on the GPU
        room = 0 if on_gpu else 1
    return list(keys[:room]), list(keys[room:])


def _models_wanted(requests, ctx):
    return (any(ctx.running_by_type.get(s) for s in MODEL_STAGES)
            or any(r.workflow_type in MODEL_STAGES for r in requests))


class GpuUsagePolicy(FIFOSchedulingPolicy):
    def __init__(self, controller):
        self.c = controller

    def select(self, candidates, ctx):
        picked = super().select(candidates, ctx)
        solves = [launch_key(r) for r in picked if r.workflow_type == "solve"]
        _, cpu = place_solves(solves, self.c, ctx, _models_wanted(candidates, ctx))
        self.c.on_cpu.update(cpu)             # read when the launch starts (exec_campaign)
        return picked


RECHECK_S = 15        # ask again this often while launches wait and nothing has changed
STALL_AFTER = 3       # "start nothing" answers in a row, with nothing running, before code starts some


def local_model_limit(table):
    """How many design and setup launches may run at once: capacity.gpus over what one claims."""
    return max(1, int(table["capacity"].get("gpus", 2) / table["claims"]["design"].get("gpus", 1) + 1e-9))


class LLMStartPolicy(FIFOSchedulingPolicy):
    """The controller LLM says which queued launches start. The call runs on its own thread; until it
    answers, nothing new starts. Every answer is logged to <workdir>/schedule.jsonl.

    Code steps in where there is nothing to decide or no answer:
    - a cancelled design's launch starts so that it can end;
    - the model is not asked while both local-model places are taken and no solve waits;
    - a solve the model saw and did not list starts anyway, one it put in "start" goes to the CPU if
      the card has no room (place_solves);
    - if the model cannot be asked, fails, or says to wait STALL_AFTER times with nothing running,
      model launches start up to the limit and every waiting solve starts."""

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
        if self.call is None and waiting and self._can_start(waiting, ctx):
            state = (frozenset(waiting), tuple(sorted(ctx.running_by_type.items())))
            if state != self.asked[0] or time.time() - self.asked[1] >= RECHECK_S:
                self.asked = (state, time.time())
                self._ask(waiting, ctx)
        return [r for k, r in waiting.items() if k in self.approved]

    def _can_start(self, waiting, ctx):
        """Could anything start now: a local-model place is free, or a solve waits."""
        return self._model_slots(ctx) > 0 or any(r.workflow_type == "solve" for r in waiting.values())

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
                   "waiting_s": round(time.time() - r.context.get("requested_at", time.time())),
                   "closest_result": closest_result(self.c, r.context["design_id"])}
            if r.workflow_type == "solve":
                s = r.context["settings"]
                failed = st.last_failure if st else None
                row.update(fidelity=s["fidelity"], solver_threads=s["solver_threads"],
                           timeout_s=s["timeout_s"],
                           gpu_failed_before="GPU solve failed" in ((failed.error or "") if failed else ""),
                           last_mesh_of_this_design=st.best_solve.mesh if st and st.best_solve else None)
            rows.append(row)
        running = [{"design_id": d, "stage": st.inflight} for d, st in self.c.designs.items()
                   if st.inflight and f"{d}/{st.inflight}/{st.launches[st.inflight]}" not in waiting]
        return {"decision_point": "schedule", "waiting": rows, "running": running,
                "gpu": gpu_solver.gpu_reading() if gpu_solver.use_gpu() else None, "cpu_cores": os.cpu_count(),
                "local_model_limit": local_model_limit(self.c.table),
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
        start, over, free = [], [], self._model_slots(ctx)
        for k in dict.fromkeys(answer.start + answer.start_on_cpu):     # in the model's own order
            if k not in waiting:
                continue
            if waiting[k].workflow_type in MODEL_STAGES:
                if free <= 0:
                    over.append(k)                # not remembered: asked again when a slot frees
                    continue
                free -= 1
            start.append(k)
        cpu = [k for k in start if k in answer.start_on_cpu and waiting[k].workflow_type == "solve"]
        why = answer.why + (f" [held by the local model limit: {', '.join(over)}]" if over else "")

        # the solves the model saw and left waiting; one that was queued after the question is asked about next
        seen = {row["id"] for row in snap["waiting"]}
        left = [k for k, r in waiting.items()
                if r.workflow_type == "solve" and k in seen and k not in start and k not in self.approved]
        if left:
            left = closest_first(left, self.c, waiting)
            start += left
            why += f" [not left queued: {', '.join(left)}]"
        for_gpu = [k for k in start if waiting[k].workflow_type == "solve" and k not in cpu]
        cpu += place_solves(for_gpu, self.c, ctx, _models_wanted(waiting.values(), ctx))[1]

        idle = not start and not sum(ctx.running_by_type.values())
        self.empty = self.empty + 1 if idle else 0
        if self.empty >= STALL_AFTER:
            self.empty = 0
            return self._without_llm(waiting, ctx, f"nothing running and told to wait {STALL_AFTER} times", snap)
        self.c.on_cpu.update(cpu)             # read when the launch starts (exec_campaign)
        self.approved.update(start)
        self._record(snap, start, why, None, cpu)

    def _model_slots(self, ctx):
        """How many more design or setup launches the limit on the local model allows."""
        busy = sum(ctx.running_by_type.get(s, 0) for s in MODEL_STAGES)
        return max(0, local_model_limit(self.c.table) - busy)

    def _compute_nearly_spent(self):
        """A limit other than cloud dollars is 98% used."""
        spent = self.c._spent()
        return any(spent.get(k, 0) >= 0.98 * v for k, v in (self.c.spending or {}).items() if v and k != "usd")

    def _without_llm(self, waiting, ctx, error, snap=None):
        waits = [k for k in waiting if k not in self.approved]
        cpu = []
        if self._compute_nearly_spent():           # do not run past the compute limits: one at a time
            start = [] if sum(ctx.running_by_type.values()) else waits[:1]
        else:
            models = closest_first([k for k in waits if waiting[k].workflow_type in MODEL_STAGES],
                                   self.c, waiting)[:self._model_slots(ctx)]
            solves = closest_first([k for k in waits if waiting[k].workflow_type == "solve"], self.c, waiting)
            gpu, cpu = place_solves(solves, self.c, ctx, _models_wanted(waiting.values(), ctx))
            start = models + gpu + cpu
        self.c.on_cpu.update(cpu)
        self.approved.update(start)
        self._record(snap, start, "", error, cpu)

    def _record(self, snap, start, why, error, cpu=()):
        with open(self.c.workdir / "schedule.jsonl", "a") as f:
            f.write(json.dumps({"ts": round(time.time(), 3), "start": start, "on_cpu": list(cpu), "why": why,
                                "error": error, "snapshot": snap}, default=str) + "\n")
        what = "start " + ", ".join(k + " on CPU" if k in cpu else k for k in start) if start else "wait"
        self.c._event(f"LLM: {what} ({why})" if error is None else f"no scheduling answer ({error}): {what}")
