"""Reads settings/checks.json: the thresholds code uses to accept, question or reject things."""
import json
import pathlib

PATH = pathlib.Path(__file__).parent.parent / "settings" / "checks.json"


def load(block):
    """One block of the file, without its _note keys."""
    data = json.loads(PATH.read_text())[block]
    return {k: v for k, v in data.items() if not k.startswith("_")}
