"""Mode rules: code decides everything, with no controller model.

rules_action() is what follows a failure; mixed uses it too. The retry wording is in prompts/builder.md and
prompts/setup.md.

A round runs the designs it was given and their reruns. No design is added.
"""
from controller.base import Action, StageController, read_script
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

    def step(self, obs, result):
        super().step(obs, result)
        if self.round is not None and not self.ended and not self.costs.has_room():     # this round's share is used up
            self._end("compute_exhausted")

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
