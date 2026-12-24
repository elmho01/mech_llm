"""Mode static: every design is launched once. A failure ends it and a result stands. The baseline of the comparison."""
from controller.base import Action, StageController


class StaticMode(StageController):
    mode = "static"
    picture_review = False
    confirm_near_limit = False

    def after_failure(self, st, rec):
        self._log(st, rec, Action("stop", why="static mode: no reruns"))
        self._settle(st)

    def after_solve(self, st, rec):
        self._keep(st, rec)
