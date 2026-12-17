"""Reads the prompt text in prompts/*.md. A file is split into sections by lines like `=== name ===`; everything
above the first such line is notes and is never sent. Files are read once per run."""
import functools
import pathlib
import re

DIR = pathlib.Path(__file__).parent.parent / "prompts"
_HEADER = re.compile(r"^=== *(\w+) *===[ \t]*$", re.M)
_SLOT = re.compile(r"\{(\w+)\}")


@functools.lru_cache(maxsize=None)
def _sections(file):
    parts = _HEADER.split((DIR / f"{file}.md").read_text(encoding="utf-8"))
    out = {}
    for name, text in zip(parts[1::2], parts[2::2]):
        if name in out:
            raise ValueError(f"prompts/{file}.md has the section {name!r} twice")
        out[name] = text.strip("\n")
    return out


def get(file, name):
    """The text of section `name` of prompts/<file>.md."""
    try:
        return _sections(file)[name]
    except KeyError:
        raise KeyError(f"prompts/{file}.md has no section '=== {name} ==='") from None


def fill(text, **values):
    """text with each {key} replaced. Braces that are not one of the keys (JSON examples) are left alone, and so is
    anything inside an inserted value."""
    return _SLOT.sub(lambda m: str(values[m[1]]) if m[1] in values else m[0], text)
