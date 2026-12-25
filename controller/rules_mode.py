"""Mode rules: code decides everything, with no controller model.

rules_action() is what follows a failure; mixed uses it too. The retry wording is in prompts/builder.md and
prompts/setup.md.

The first round runs the designs it was given. A later round does not stop at those: whenever a local-model slot is free
and the budget has room, the planner writes one more design, up to max_designs in the round.
"""
import concurrent.futures

from campaign import calls
from campaign.aucam_run import GPU_SLOTS
from controller import controller_llm as C
from controller.base import Action, DesignState, StageController, read_script
from core import scoring
from stages.launch import design_hint, length_hint, retry_prompt, setup_hint


def rules_action(st, rec, rerun_cap):
    """What the rules do after a failed stage: rerun it with a hint, or stop.

    A failure that a new design could cure (geometry_fault: a missing interface, a failed face list or mesh) reruns the
    design. A rejected face choice, or a deck or solve that other faces could cure, reruns the setup. A model error, a
    timeout and anything else stop."""
    if st.reruns >= rerun_cap:
        return Action("stop", why=f"rerun cap of {rerun_cap} reached")
    if rec.stage == "design":
        if rec.reason == "builder_length":
            return Action("rerun", "design", length_hint(), f"design failed: {rec.reason}")
        script = read_script(rec.script_path)
        if script is None:
            return Action("stop", why=f"design failed with no script to retry from: {rec.reason}")
        return Action("rerun", "design", design_hint(script, rec.error, rec.reason), f"design failed: {rec.reason}")
    if rec.signals.get("geometry_fault"):
        script = read_script(st.design.script_path if st.design else None)
        if script is None:
            return Action("stop", why="geometry fault but the design script is missing")
        return Action("rerun", "design", retry_prompt(script, rec.error), f"geometry fault: {rec.reason}")
    if rec.stage == "setup" and rec.reason == "invalid_choice":
        return Action("rerun", "setup", setup_hint(rec.error), "setup: invalid_choice")
    if rec.signals.get("fixable_by_setup"):
        return Action("rerun", "setup", setup_hint(rec.error), f"{rec.stage} failed, a new face choice could cure it")
    return Action("stop", why=f"no rule for reason {rec.reason!r} at stage {rec.stage}")


class RulesMode(StageController):
    mode = "rules"
    max_rounds = 3
    splits_budget = True
    max_designs = 100                # of a round after the first, the ones it started with included
    plan_failure_cap = 3             # planner failures in a row after which no more designs are asked for

    def __init__(self, jobs, **options):
        super().__init__(jobs, **options)
        self.template = jobs[0] if jobs else None       # a new design is a copy of it with the planner's instructions
        self.planning = []                              # designs the planner is writing
        self.added = self.plan_failures = 0
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=GPU_SLOTS, thread_name_prefix="rules")

    def shutdown(self):
        """Release the worker threads. A call still waiting on the network ends at its own time limit."""
        self.pool.shutdown(wait=False, cancel_futures=True)

    def step(self, obs, result):
        super().step(obs, result)
        if self.round is not None and not self.ended and not self.costs.has_room():     # this round's share is used up
            self._end("compute_exhausted")
        self._collect_designs()
        self._ask_designs()

    def is_goal_reached(self):
        """AuCaM ends the campaign when this is true."""
        return self.all_terminal() and (self.ended or not (self.planning or self._wants_design()))

    # ---- new designs, in a round after the first ----
    def _wants_design(self):
        return (self.round is not None and self.round.number > 1 and self.variant_planner is not None
                and self.started and not self.ended and self.plan_failures < self.plan_failure_cap
                and self.costs.has_room() and len(self.designs) + len(self.planning) < self.max_designs)

    def _ask_designs(self):
        """One planner call for every local-model slot that no design or setup launch is using."""
        busy = sum(st.inflight in ("design", "setup") for st in self.designs.values())
        while busy + len(self.planning) < GPU_SLOTS and self._wants_design():
            self.planning.append(self.pool.submit(self._plan_worker, self._history()))

    def _history(self):
        """What the planner reads about the designs so far."""
        out = []
        for did, st in self.designs.items():
            row = {"design": did, "intent": st.job.intent, "state": "finished" if st.terminal else "in progress"}
            if st.best_solve is not None:
                metrics = (st.best_solve.result or {}).get("metrics") or {}
                row["results"] = C.limit_lines(scoring.check(metrics, self.limits, st.best_solve.fidelity))
            elif st.last_failure is not None:
                row["failed"] = f"{st.last_failure.stage}: {st.last_failure.reason}"
            out.append(row)
        return out

    def _plan_worker(self, history):
        """Runs on a pool thread. AuCaM charges the call like every other; it is on the round's planner row."""
        with self.switch.active(), calls.through(self.broker, abandoned=lambda: self.ended,
                                                 row=(self.round_no, "planner", "", 0)):
            return self.variant_planner(history, None)

    def _collect_designs(self):
        for future in [f for f in self.planning if f.done()]:
            self.planning.remove(future)
            if self.ended:
                continue
            try:
                item = future.result()
            except Exception as e:                      # a bad reply, a timeout, no budget for the call
                self.plan_failures += 1
                self.log.both(f"no new design: the planner gave none ({type(e).__name__}: {e})"[:300])
                continue
            self.plan_failures = 0
            self._add_design(item)

    def _add_design(self, item):
        self.added += 1
        new_id = C.variant_id(set(self.designs), self.template.design_id, None)
        job = self.template.model_copy(update={
            "intent": item.intent, "prompt": item.prompt, "setup_prompt": item.setup_prompt,
            "param_ranges": item.param_ranges, "design_id": new_id, "parent_ids": [],
            "seed": (self.template.seed or 0) + 7919 * self.added})
        st = self.designs[new_id] = DesignState(job=job)
        self._queue(st, "design")
        self.log.event(f"{new_id}  queued (new design): {job.intent}")

    def _launch_settings(self, st, stage):
        return self._hotter(st, stage)

    def after_failure(self, st, rec):
        action = rules_action(st, rec, self.rerun_cap)
        self._log(st, rec, action)
        st.closer = ("rules", action.why)
        if action.kind == "rerun":
            self._rerun(st, rec, action.stage, action.hint)
        else:
            self._settle(st)

    def after_solve(self, st, rec):
        if self._near(st):
            self._solve_finer(st, rec)
        else:
            self._keep(st, rec)
