"""The materials a part can be made of, read from settings/materials.csv. To add one, add a row there.

Units are mm, N, MPa and tonnes (steel at 7850 kg/m3 is 7.85e-9 t/mm3). The analysis treats every material as the
same in all directions, so a wood result is optimistic wherever the load crosses the grain.
"""
import pathlib

import pandas as pd

CSV = pathlib.Path(__file__).parent.parent / "settings" / "materials.csv"
PROPERTIES = ["E_mpa", "nu", "density_t_mm3", "yield_mpa"]


def _load():
    table = pd.read_csv(CSV, index_col="name")
    if not table.index.is_unique:
        raise ValueError(f"{CSV}: two rows have the same name")
    numbers = table[PROPERTIES].astype(float)
    bad = numbers.index[numbers.isna().any(axis=1)]
    if len(bad):
        raise ValueError(f"{CSV}: a value is missing for {', '.join(map(str, bad))}")
    return numbers.to_dict("index")


MATERIALS = _load()          # {"steel_generic": {"E_mpa": 210000.0, "nu": 0.3, ...}, ...}


def describe(name):
    m = MATERIALS[name]
    return (f"E {m['E_mpa'] / 1000:g} GPa, Poisson {m['nu']:g}, density {m['density_t_mm3'] * 1e12:g} kg/m3, "
            f"yield {m['yield_mpa']:g} MPa")
