"""The value table: value_table.json, the one file of numbers a campaign is run with.

load_table() reads it (or a path, or a dict), checks the run settings and the bounds, and fills in the optional
blocks bounds, controller and goal from the defaults in controller_llm.py. A campaign takes the loaded table as
`table`; run_campaign.py --table PATH swaps in another file.

Blocks: settings (the defaults of every launch), rerun and rules (what happens after a failure), parallel,
capacity and claims (how much runs at once and what each stage takes), limits (spending limit per stage),
bounds, controller and goal (the llm and mixed modes; see controller_llm.py).
"""
import copy
import json
import pathlib

import controller_llm as C
from stage_schemas import RunSettings

TABLE_PATH = pathlib.Path(__file__).parent / "value_table.json"
STAGES = ("design", "setup", "solve")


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
    table["controller"] = {**copy.deepcopy(C.DEFAULT_CONTROLLER), **C.clean(table.get("controller"))}
    table["goal"] = {**C.DEFAULT_GOAL, **C.clean(table.get("goal"))}
    return table
