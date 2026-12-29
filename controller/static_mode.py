"""Mode static: every design is launched once and a failure ends it. The baseline of the comparison.

A result near a limit is solved again on a finer mesh, as in rules (after_solve), so that every mode judges a design the
same way.

With --max-designs N it also keeps adding designs while the budget has room, up to N, the way rules does. Nothing is fed
back: the planner reads only the intents of the designs so far (so as not to repeat one), not how they did."""
from controller.base import Action
from controller.rules_mode import RulesMode


class StaticMode(RulesMode):
    mode = "static"
    max_rounds = 1
    splits_budget = False
    picture_review = False

    def after_failure(self, st, rec):
        self._log(st, rec, Action("stop", why="static mode: no reruns"))
        self._settle(st)

    def _may_add(self):
        """As in RulesMode, but in the only round there is."""
        return (len(self.designs) < self.max_designs and self.variant_planner is not None
                and self.plan_failures < self.plan_failure_cap and self.costs.has_room())

    def _history(self):
        """The intents only: no states, results or failures."""
        return [{"design": design_id, "intent": st.job.intent} for design_id, st in self.designs.items()]
