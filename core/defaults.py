"""The default values a run uses, and changes to them (session.py, modes with open_suggestions).

The evolution agent may propose a new value for any of them, from the results or from what the user typed. Nothing
changes until the user approves it, and an approved change holds for the rest of that session only: value_table.json
is not written.

A default is named by its place: a value table entry ("rounds.failure_limit", "limits.solve.cpu_hours"), a spending
limit ("spending.usd") or "designs_per_round". New entries cannot be added. The spending limits and the machine's
capacity cannot be changed while a session runs: they are the limits of its one AuCaM campaign.
"""
import copy
from dataclasses import dataclass

from core import llm
from stages.stage_schemas import RunSettings

BLOCKS = ("settings", "rerun", "rules", "parallel", "capacity", "claims", "limits", "bounds", "controller", "goal",
          "rounds")
SPENDING = ("usd", "cpu_hours", "gpu_hours")
# entries that must be at least 1; every other number only has to be 0 or more
AT_LEAST_ONE = ("designs_per_round", "rounds.max_rounds", "rounds.failure_limit", "goal.feasible_designs",
                "capacity.gpus", "parallel.design", "parallel.setup", "parallel.solve", "controller.max_designs",
                "claims.design.cpus", "claims.setup.cpus", "claims.solve.cpus")
ABOVE_ZERO = ("limits.", "spending.", "controller.decide_timeout_s", "controller.plan_timeout_s")
LONGEST_WAIT_S = 117                          # the longest a controller or planner answer is waited for
FIXED = ("spending.", "capacity.")            # AuCaM takes these when the campaign starts


@dataclass
class DefaultChange:
    path: str
    old: object
    new: object
    reason: str = ""
    note: str = ""               # what else the change does, shown with it

    def line(self):
        return f"{self.path}: {_show(self.old)} -> {_show(self.new)}" + (f" ({self.note})" if self.note else "")


def _show(v):
    return "not set" if v is None else str(v)


def current(table, n, rounds, spending):
    """Every default as {path: value}, with what the session is using now."""
    out = {}

    def walk(prefix, value):
        if isinstance(value, dict):
            for k, v in value.items():
                if not k.startswith("_"):
                    walk(f"{prefix}.{k}", v)
        else:
            out[prefix] = value

    for block in BLOCKS:
        walk(block, table.get(block) or {})
    out["rounds.max_rounds"] = rounds
    out["designs_per_round"] = n
    for k in SPENDING:
        out[f"spending.{k}"] = (spending or {}).get(k)
    return out


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _typed(path, old, new):
    """`new` in the type of `old`. Raises ValueError."""
    if path.startswith("settings."):
        key = path.split(".", 1)[1]
        value = getattr(RunSettings.model_validate({key: new}), key)
        if key == "profile" and value is not None and value not in llm.config()["profiles"]:
            raise ValueError(f"the profiles are {', '.join(llm.config()['profiles'])}")
        return value
    if path.startswith("bounds."):
        if not (isinstance(new, list) and len(new) == 2 and all(map(_number, new)) and new[0] <= new[1]):
            raise ValueError("a bound is [low, high]")
        return new
    if isinstance(old, bool):
        if not isinstance(new, bool):
            raise ValueError("must be true or false")
        return new
    if isinstance(old, str):
        if not isinstance(new, str) or not new.strip():
            raise ValueError("must be a text")
        return new.strip()
    if not _number(new):
        raise ValueError("must be a number")
    if isinstance(old, int) and not path.startswith(("limits.", "spending.")):
        if new != int(new):
            raise ValueError("must be a whole number")
        return int(new)
    return float(new)


def check(path, new, values):
    """(value, None) when `new` may replace values[path], else (None, why)."""
    if path not in values:
        return None, f"{path!r} is not a default of this run"
    if path.startswith(FIXED):
        return None, f"{path}: fixed while the session runs (a limit of its AuCaM campaign)"
    old = values[path]
    try:
        value = _typed(path, old, new)
    except ValueError as e:
        return None, f"{path}: {' '.join(str(e).split())[:200]}"
    if _number(value):
        if path in AT_LEAST_ONE and value < 1:
            return None, f"{path}: must be at least 1"
        if path.startswith(ABOVE_ZERO) and value <= 0:
            return None, f"{path}: must be more than 0"
        if value < 0:
            return None, f"{path}: must not be negative"
        if path in ("controller.decide_timeout_s", "controller.plan_timeout_s") and value > LONGEST_WAIT_S:
            return None, f"{path}: at most {LONGEST_WAIT_S}"
    if path.startswith("claims.") and path.endswith(".cpus") and value > values.get("capacity.cpus", value):
        return None, f"{path}: more than capacity.cpus, so the stage could never start"
    if path.startswith("claims.") and path.endswith(".gpus") and value > values.get("capacity.gpus", value):
        return None, f"{path}: more than capacity.gpus, so the stage could never start"
    if path == "capacity.gpus" and any(v > value for k, v in values.items()
                                       if k.startswith("claims.") and k.endswith(".gpus")):
        return None, f"{path}: a stage claims more than that, so it could never start"
    if value == old:
        return None, f"{path}: the same as now"
    return value, None


def proposals(items, values):
    """(changes, dropped) from the model's default_changes: [{"setting", "value", "reason"}], value already parsed."""
    changes, dropped = [], []
    for item in items:
        path = str(item.get("setting"))
        value, why = check(path, item.get("value"), values)
        if why:
            dropped.append(why)
            continue
        if any(c.path == path for c in changes):
            dropped.append(f"{path}: proposed twice")
            continue
        change = DefaultChange(path, values[path], value, str(item.get("reason") or "")[:300])
        key = path.split(".", 1)[-1]
        bound = values.get(f"bounds.{key}")
        if path.startswith("settings.") and bound and _number(value) and not bound[0] <= value <= bound[1]:
            change.note = f"also widens what the controller may set, bounds.{key}, to include it"
        changes.append(change)
    return changes, dropped


def apply(change, table, n, spending):
    """(table, n, spending) with one approved change; the ones passed in are not modified."""
    table, spending = copy.deepcopy(table), copy.deepcopy(spending)
    if change.path == "designs_per_round":
        return table, change.new, spending
    block, *keys = change.path.split(".")
    if block == "spending":
        spending = dict(spending or {})
        spending[keys[0]] = change.new
        return table, n, spending
    place = table[block]
    for key in keys[:-1]:
        place = place[key]
    place[keys[-1]] = change.new
    bound = table["bounds"].get(keys[-1]) if block == "settings" else None
    if bound and _number(change.new):
        table["bounds"][keys[-1]] = [min(bound[0], change.new), max(bound[1], change.new)]
    return table, n, spending
