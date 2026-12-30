"""Mode mixed: the model decides inside the caps, the rules take the routine failures, and code starts the launches.

Everything not here is as in llm_mode.py.
"""
from aucam.scheduler import FIFOSchedulingPolicy

from controller import controller_llm as C
from controller.base import StageController
from controller.llm_mode import BOUNDS, LLMMode
from controller.rules_mode import rules_action


class MixedMode(LLMMode):
    mode = "mixed"
    run_settings = StageController.run_settings     # code meshes at a fidelity level and judges the mesh
    bounds = BOUNDS
    stop_repeats = True
    capped = True
    model_starts_launches = False
    picks_first_settings = False

    # a finer solve is one fidelity level up, as in static and rules
    _note_solve = StageController._note_solve
    _confirmed = StageController._confirmed
    _finer_solve_failed = StageController._finer_solve_failed

    def _may_solve_finer(self, st):
        return True

    def start_policy(self):
        return FIFOSchedulingPolicy()

    def _reply_form(self):
        return C.ReplyIn

    # ---- the rules' part ----
    def after_failure(self, st, rec):
        """The rules fix a failed design, an unreadable face choice and a long or cut support hole, once
        per stage; anything else goes to the model."""
        routine = rec.stage == "design" or (rec.stage == "setup"
                                            and rec.reason in ("invalid_choice", "long_bore", "cut_hole"))
        if not routine or rec.stage in st.rule_fixed or st.reruns >= self.rerun_cap:
            return super().after_failure(st, rec)
        action = rules_action(st, rec, self.rerun_cap)
        if action.kind == "rerun":
            st.rule_fixed.add(rec.stage)
        self._log(st, rec, action, decider="rules")
        self._do_rules_action(st, rec, action)

    def after_solve(self, st, rec):
        """Code solves a result near a limit again, one level finer, before the model is asked."""
        if not self._check_goal() and self._near(st):
            self._solve_finer(st, rec)
        else:
            super().after_solve(st, rec)

    def _fallback(self, st, rec, why, call=None, reply=None, err=None, applied=(), rejected=()):
        """The model could not decide: the rules take a failure."""
        if rec.status != "failed":
            return super()._fallback(st, rec, why, call, reply, err, applied, rejected)
        self.fallbacks += 1
        st.awaiting = None
        action = rules_action(st, rec, self.rerun_cap)
        self.log.llm(st, rec, call, reply, err, f"fallback: {why}"[:160] + " -> rules", list(applied), list(rejected),
                     action=action)
        st.closer = ("rules", action.why)
        self._do_rules_action(st, rec, action)

    def _do_rules_action(self, st, rec, action):
        if action.kind == "rerun":
            self._rerun(st, rec, action.stage, action.hint, hotter=True)
        else:
            self._settle(st, rec)
