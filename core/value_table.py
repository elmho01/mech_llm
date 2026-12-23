"""The value table: value_table.json, the one file of numbers a campaign is run with.

load_table() reads it (or a path, or a dict), checks the run settings and the bounds, and fills in the optional
blocks bounds, controller and goal from the defaults in controller_llm.py. A campaign takes the loaded table as
`table`; run_campaign.py --table PATH swaps in another file.

Blocks: settings (the defaults of every launch), rerun and rules (what happens after a failure), parallel,
capacity and claims (how much runs at once and what each stage takes), limits (spending limit per stage; local
tokens are tracked, never limited: a table that limits them is refused),
bounds, controller and goal (modes with the cloud controller; see controller_llm.py), and rounds (session.py).
Who decides what, per mode, is not here: it is in settings/modes.csv (mode_rules.py).
"""
import copy
import json
import pathlib

from controller import controller_llm as C
from stages.stage_schemas import RunSettings

TABLE_PATH = pathlib.Path(__file__).parent.parent / "settings" / "value_table.json"
STAGES = ("design", "setup", "solve")
CPU_THREADS = 16          # capacity.cpus when a table does not give it: CPU threads in use at once


def cpu_threads(table):
    """How many CPU threads a campaign may use at once."""
    return max(1, int(table["capacity"].get("cpus") or CPU_THREADS))


def local_model_limit(table):
    """How many local-model calls run at once: the GPUs, divided by what one design or setup stage claims."""
    return max(1, int(table["capacity"].get("gpus", 2) / table["claims"]["design"].get("gpus", 1) + 1e-9))


def for_mode(table, rules):
    """The table a mode runs with: value_table.json's setup_prepares block over the rest when the mode prepares the
    simulation in setup (rules.setup_prepares). Returns a new table, or the one given."""
    block = table.get("setup_prepares")
    if not rules.setup_prepares or not block:
        return table
    out = copy.deepcopy(table)
    out["settings"].update(C.clean(block.get("settings")))
    out["limits"].update(copy.deepcopy(C.clean(block.get("limits"))))
    RunSettings.model_validate(out["settings"])
    return out


def load_table(table=None):
    """The value table: None for value_table.json, a path, or a dict (copied). Checks the run settings. The
    blocks bounds, controller and goal are optional: a table without them gets the defaults of controller_llm,
    and a table with them is merged over those key by key."""
    if table is None:
        table = TABLE_PATH
    if not isinstance(table, dict):
        table = json.loads(pathlib.Path(table).read_text())
    table = copy.deepcopy(table)
    RunSettings.model_validate(table["settings"])
    for key in ("rerun", "rules", "parallel", "capacity", "claims", "limits"):
        if key not in table:
            raise ValueError(f"value table has no {key!r}")
    for key in ("parallel", "claims", "limits"):
        missing = [s for s in STAGES if s not in table[key]]
        if missing:
            raise ValueError(f"value table {key!r} has no entry for {missing}")
    table["bounds"] = {**copy.deepcopy(C.DEFAULT_BOUNDS), **C.clean(table.get("bounds"))}
    for key, pair in table["bounds"].items():
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0] <= pair[1]):
            raise ValueError(f"value table bounds {key!r} must be [low, high], not {pair!r}")
    moved = [f"controller.{k}: {where}" for k, where in C.MOVED_TO_MODES.items()
             if k in (table.get("controller") or {})]
    if moved:
        raise ValueError("value table: " + "; ".join(moved) + ". Remove it from the table.")
    limited = (["rules.design_token_cap"] if "design_token_cap" in table["rules"] else []) + \
        [f"limits.{s}.local_tokens" for s in STAGES if "local_tokens" in table["limits"][s]]
    if limited:
        raise ValueError(f"value table: {', '.join(limited)}: local tokens are no longer limited (they are tracked "
                         "and shown with their electricity cost in live_view.py). Remove it from the table.")
    table["controller"] = {**copy.deepcopy(C.DEFAULT_CONTROLLER), **C.clean(table.get("controller"))}
    table["goal"] = {**C.DEFAULT_GOAL, **C.clean(table.get("goal"))}
    table["rounds"] = {**C.DEFAULT_ROUNDS, **C.clean(table.get("rounds"))}
    return table
