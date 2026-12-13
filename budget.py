"""The cost cap of a campaign: what it may spend, what it has spent, and whether there is room for more.

Nothing is counted here. Every model call and every tool run is written to the ledger (ledger.py), tagged with the
campaign's run_id, and this module reads the totals back. The cloud price of one call is worked out in llm.price().

The limits are a dict per dimension, for example {"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}.
  usd                       cloud dollars (the controller and the planner); checked by this module only
  cpu_hours, gpu_hours,
  cloud_tokens,
  local_tokens              also metered and enforced by AuCaM (AUCAM_DIMS). local_tokens is limited only if
                            --spending names it; by default local tokens are tracked, not limited

Who uses it
  run_campaign.py       limits_from_option: the default limits and the --spending option
  exec_campaign.py      aucam_limits: what AuCaM is asked to enforce; remaining: what is left at the end
  campaign_controller   one Budget per campaign (controller.costs): has_room() before every launch and model call
  gpu_policy.py         compute_nearly_spent(): one launch at a time near the compute limits
"""
import json
import time

import checks
import ledger

_CHECKS = checks.load("budget")
DEFAULT_LIMITS = _CHECKS["default_limits"]      # per campaign, in modes with the cloud controller
AUCAM_DIMS = ("cloud_tokens", "local_tokens", "cpu_hours", "gpu_hours")   # the dimensions AuCaM meters itself
NEAR_LIMIT = _CHECKS["near_limit"]                      # a dimension counts as used up at this share of its limit


def limits_from_option(text, needs_budget):
    """The --spending JSON; else the default limits when the mode needs a budget (cloud_controller); else None."""
    if text:
        return json.loads(text)
    return dict(DEFAULT_LIMITS) if needs_budget else None


def _read_ledger(read, default):
    """A row being written while the ledger is read can be cut off: read again a few times."""
    for attempt in range(4):
        try:
            return read()
        except ValueError:
            time.sleep(0.05 * (attempt + 1))
    return default


class Budget:
    """The limits of one campaign and what the ledger says it has used so far."""

    def __init__(self, limits, run_id):
        self.limits = dict(limits or {})
        self.run_id = run_id

    def spent(self):
        """Used so far, in the dimensions of the limits, summed over every ledger row of this campaign."""
        t = _read_ledger(lambda: ledger.totals(run_id=self.run_id), {})
        return {"local_tokens": t.get("local_tokens", 0), "cloud_tokens": t.get("cloud_tokens", 0),
                "cpu_hours": t.get("cpu_core_s", 0.0) / 3600, "gpu_hours": t.get("gpu_s", 0.0) / 3600,
                "usd": t.get("usd", 0.0)}

    def controller_usd(self):
        """Cloud dollars of the controller's own model calls."""
        rows = _read_ledger(lambda: ledger.rows(run_id=self.run_id, role="controller", kind="llm"), [])
        return ledger.total(rows)["usd"]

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

    def aucam_limits(self):
        """The part of the limits AuCaM enforces itself (cloud dollars it does not know)."""
        return {k: v for k, v in self.limits.items() if k in AUCAM_DIMS}
