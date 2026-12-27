"""Mode rules: code decides everything, with no controller model.

rules_action() is what follows a failure; mixed uses it too. The retry wording is in prompts/builder.md and
prompts/setup.md.

A round runs the designs it was given and their reruns. With --max-designs N, round 2 and later also add designs: when
a local-model slot is free and the budget has room, the planner writes a new one, up to N designs in the round. Round 1
never adds any.
"""
import concurrent.futures
import time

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
    plan_timeout_s = 90              # the planner's call for an added design
    plan_failure_cap = 3             # planner failures in a row after which no more designs are added

    def __init__(self, jobs, **options):
        """options: as in StageController."""
        super().__init__(jobs, **options)
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner")
        self.plan_call = None                        # the planner's call in flight
        self.plan_failures = 0                  # in a row
        self.n_added = 0                        # designs added so far, for their seeds

    def shutdown(self):
        """Release the worker thread. A call still waiting on the network ends at its own time limit."""
        self.pool.shutdown(wait=False, cancel_futures=True)

    def step(self, obs, result):
        super().step(obs, result)
        if self.round is not None and not self.ended and not self.costs.has_room():     # this round's share is used up
            self._end("compute_exhausted")
        if not self.ended:
            self._add_designs()

    def is_goal_reached(self):
        """Every design is finished and none will be added."""
        return self.all_terminal() and (self.ended or (self.plan_call is None and not self._may_add()))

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

    # ---- new designs, with --max-designs ----
    def _may_add(self):
        return (self.round_no > 1 and len(self.designs) < self.max_designs and self.variant_planner is not None
                and self.plan_failures < self.plan_failure_cap and self.costs.has_room())

    def _add_designs(self):
        """Take the planner's design when it is ready, and ask for the next one when a local-model slot is free."""
        if self.plan_call is not None:
            self._take_plan()
        busy = sum(st.inflight in ("design", "setup") for st in self.designs.values())
        if self.plan_call is None and busy < GPU_SLOTS and self._may_add():
            call = {"t0": time.time(), "dropped": False, "history": self._history()}
            call["future"] = self.pool.submit(self._ask_planner, call)
            self.plan_call = call

    def _ask_planner(self, call):
        """Runs on the pool thread. AuCaM charges the call like every other; it is on the round's planner row."""
        with self.switch.active(), calls.through(self.broker, abandoned=lambda: call["dropped"],
                                                 row=(self.round_no, "planner", "", 0)):
            return self.variant_planner(call["history"], None)

    def _take_plan(self):
        call, item = self.plan_call, None
        if call["future"].done():
            try:
                item, why = call["future"].result(), "an empty reply"
            except Exception as e:              # an API error, a refusal, a plan that failed its check
                why = f"{type(e).__name__}: {e}"[:300]
        elif time.time() - call["t0"] > self.plan_timeout_s:
            call["dropped"], why = True, "timeout"
        else:
            return
        self.plan_call = None
        if item is None:
            self.plan_failures += 1
            self.log.both(f"no new design: the planner gave none ({why})")
            return
        self.plan_failures = 0
        self._add_design(item)

    def _add_design(self, item):
        """Queue the planner's design: a copy of the round's first job with its own instructions, id and seed."""
        self.n_added += 1
        base = next(iter(self.designs.values())).job
        new_id = C.variant_id(set(self.designs), base.design_id, None)
        job = base.model_copy(update={"intent": item.intent, "prompt": item.prompt, "setup_prompt": item.setup_prompt,
                                      "param_ranges": item.param_ranges, "design_id": new_id, "parent_ids": [],
                                      "seed": (base.seed or 0) + 7919 * self.n_added})
        self.designs[new_id] = DesignState(job=job)
        self._queue(self.designs[new_id], "design")
        self.log.event(f"{new_id}  queued (new variant): {job.intent}")

    def _history(self):
        """What the planner reads about the round's designs so far."""
        rows = []
        for design_id, st in self.designs.items():
            state = (st.disposition or "done") if st.terminal else f"running:{st.inflight}" if st.inflight else "idle"
            row = {"design": design_id, "intent": st.job.intent, "state": state}
            if st.best_solve is not None:
                metrics = (st.best_solve.result or {}).get("metrics") or {}
                row["results"] = C.limit_lines(scoring.check(metrics, self.limits, st.best_solve.fidelity))
            elif st.last_failure is not None:
                row["failed"] = f"{st.last_failure.stage}: {st.last_failure.reason}"
            rows.append(row)
        return rows

    def _drop_questions(self):
        """The round is over: the planner's answer is not waited for."""
        if self.plan_call is not None:
            self.plan_call["dropped"], self.plan_call = True, None
