"""The cost cap of a campaign: what it may spend, what it has spent, and whether there is room for more.

Nothing is counted here. AuCaM is the only budget tracker: every limit below is in its campaign's spending, every
model call and stage runs as a workflow that reports what it used, and this module reads AuCaM's totals
(observe). A session is one AuCaM campaign, so a round counts what AuCaM charged since the round began, and a
round's limits may be a share of the campaign's (session.py). The price of a cloud call is llm.price().

The limits are a dict per dimension, for example {"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}.
  usd                       cloud dollars, every cloud call of the campaign
  cpu_hours, gpu_hours,
  cloud_tokens,
  local_tokens              local_tokens is limited only if --spending names it; by default local tokens are
                            tracked, not limited

Who uses it
  run_campaign.py       limits_from_option: the default limits and the --spending option
  live_campaign.py      remaining: what is left at the end
  campaign_controller   one Budget per round (controller.costs): has_room() before every launch and model call
  gpu_policy.py         compute_nearly_spent(): one launch at a time near the compute limits
"""
import json

from core import checks

_CHECKS = checks.load("budget")
DEFAULT_LIMITS = _CHECKS["default_limits"]      # per campaign, in modes with the cloud controller
NEAR_LIMIT = _CHECKS["near_limit"]                      # a dimension counts as used up at this share of its limit


def limits_from_option(text, needs_budget):
    """The --spending JSON; else the default limits when the mode needs a budget (cloud_controller); else None."""
    if text:
        return json.loads(text)
    return dict(DEFAULT_LIMITS) if needs_budget else None


class Budget:
    """The limits of one round and what AuCaM has charged it."""

    KEYS = ("local_tokens", "cloud_tokens", "cpu_hours", "gpu_hours", "usd")

    def __init__(self, limits, ledger=None, round_no=1):
        self.limits = dict(limits or {})
        self.ledger, self.round = ledger, round_no      # ledger.Ledger: the rows, for the controller's own dollars
        self.view = None                  # AuCaM's budget observation
        self.base = None                  # what AuCaM had charged when this round began

    def observe(self, view):
        """Take obs["budget"] of an AuCaM poll: from then on it is what spent() reads."""
        if view is None:
            return
        self.view = view
        if self.base is None:
            self.base = dict(view.get("spent") or {})

    def spent(self):
        """What AuCaM has charged since this round began (nothing before AuCaM's first poll)."""
        spent = (self.view or {}).get("spent") or {}
        base = self.base or {}
        return {k: max(0.0, spent.get(k, 0) - base.get(k, 0)) for k in self.KEYS}

    def controller_usd(self):
        """Cloud dollars of the controller's own model calls in this round."""
        if self.ledger is None:
            return 0.0
        return sum(r["usd"] for r in self.ledger.rows(round=self.round, stage="controller"))

    def has_room(self):
        """Room for one more launch or model call: every limited dimension is under 98% used."""
        if not self.limits:
            return True
        spent = self.spent()
        return all(spent.get(k, 0) < NEAR_LIMIT * v for k, v in self.limits.items() if v)

    def compute_nearly_spent(self):
        """A limit other than cloud dollars is 98% used."""
        spent = self.spent()
        return any(spent.get(k, 0) >= NEAR_LIMIT * v for k, v in self.limits.items() if v and k != "usd")

    def snapshot(self):
        """What the controller model is shown about the budget."""
        spent = self.spent()
        return {"spending": self.limits,
                "spent": {k: round(spent.get(k, 0), 4) for k in self.limits},
                "remaining_fraction": {k: round(max(0.0, 1 - spent.get(k, 0) / v), 3)
                                       for k, v in self.limits.items() if v},
                "controller_usd": round(self.controller_usd(), 5)}

    def remaining(self, spent):
        """Limit minus `spent`, per dimension."""
        return {k: round(v - spent.get(k, 0), 6) for k, v in self.limits.items()}
