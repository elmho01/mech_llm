"""Loads the text and tables a person edits: the prompts (prompts/*.md) and the materials (settings/materials.csv).

    prompt("builder", "system")        the text under the line "=== system ===" of prompts/builder.md
    fill(text, script=...)             the text with {script} replaced
    MATERIALS["steel_generic"]         that row of materials.csv as a dict

Everything above the first "=== name ===" line of a prompt file is notes and is never sent.
"""
import functools
import pathlib
import re

import pandas as pd

ROOT = pathlib.Path(__file__).parent.parent
PROMPTS = ROOT / "prompts"
MATERIALS_CSV = ROOT / "settings" / "materials.csv"
PROPERTIES = ["E_mpa", "nu", "density_t_mm3", "yield_mpa"]
_HEADER = re.compile(r"^=== *(\w+) *===[ \t]*$", re.M)
_SLOT = re.compile(r"\{(\w+)\}")


# ---------------- prompts ----------------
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


# ---------------- materials ----------------
# Units are mm, N, MPa and tonnes (steel at 7850 kg/m3 is 7.85e-9 t/mm3). The analysis treats every material as the same
# in all directions, so a wood result is optimistic wherever the load crosses the grain.
def _read_materials():
    table = pd.read_csv(MATERIALS_CSV, index_col="name")
    if not table.index.is_unique:
        raise ValueError(f"{MATERIALS_CSV}: two rows have the same name")
    numbers = table[PROPERTIES].astype(float)
    bad = numbers.index[numbers.isna().any(axis=1)]
    if len(bad):
        raise ValueError(f"{MATERIALS_CSV}: a value is missing for {', '.join(map(str, bad))}")
    return numbers.to_dict("index")


MATERIALS = _read_materials()          # {"steel_generic": {"E_mpa": 210000.0, "nu": 0.3, ...}, ...}


def describe_material(name):
    m = MATERIALS[name]
    return (f"E {m['E_mpa'] / 1000:g} GPa, Poisson {m['nu']:g}, density {m['density_t_mm3'] * 1e12:g} kg/m3, "
            f"yield {m['yield_mpa']:g} MPa")
