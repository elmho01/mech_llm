"""The machine and what each stage takes of it, from settings/value_table.json. (Goes in the next step.)

Blocks: parallel (launches of a stage at once), capacity (the CPU threads and local-model streams a round may use), claims
(what a launch holds while it runs) and limits (the spending limit of one launch).
"""
import json
import pathlib

TABLE_PATH = pathlib.Path(__file__).parent.parent / "settings" / "value_table.json"
STAGES = ("design", "setup", "solve")


def load_table():
    return json.loads(TABLE_PATH.read_text())


def cpu_threads(table):
    """How many CPU threads a campaign may use at once."""
    return table["capacity"]["cpus"]


def local_model_limit(table):
    """How many local-model calls run at once: the GPUs, divided by what one design or setup stage claims."""
    return max(1, int(table["capacity"]["gpus"] / table["claims"]["design"]["gpus"] + 1e-9))
