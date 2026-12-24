"""Reads the prompt text in prompts/*.md, and makes run folders.

    prompt("builder", "system")        the text under the line "=== system ===" of prompts/builder.md
    fill(text, script=...)             the text with {script} replaced
    new_dir("designs")                 makes runs/designs/<MMDD_HHMMSS>

Everything above the first "=== name ===" line of a prompt file is notes and is never sent.
"""
import datetime
import functools
import pathlib
import re

PROMPTS = pathlib.Path(__file__).parent.parent / "prompts"
RUNS = pathlib.Path("runs")
_HEADER = re.compile(r"^=== *(\w+) *===[ \t]*$", re.M)
_SLOT = re.compile(r"\{(\w+)\}")


@functools.lru_cache(maxsize=None)
def _sections(file):
    parts = _HEADER.split((PROMPTS / f"{file}.md").read_text(encoding="utf-8"))
    out = {}
    for name, text in zip(parts[1::2], parts[2::2]):
        if name in out:
            raise ValueError(f"prompts/{file}.md has the section {name!r} twice")
        out[name] = text.strip("\n")
    return out


def prompt(file, name):
    sections = _sections(file)
    if name not in sections:
        raise KeyError(f"prompts/{file}.md has no section '=== {name} ==='")
    return sections[name]


def fill(text, **values):
    """Braces that are not one of the names (JSON examples) are left alone, and so is anything inside a value."""
    return _SLOT.sub(lambda m: str(values[m[1]]) if m[1] in values else m[0], text)


def new_dir(kind):
    d = RUNS / kind / datetime.datetime.now().strftime("%m%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    return d
