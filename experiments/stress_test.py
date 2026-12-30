"""Tries the two support hole checks on made-up shapes and on 10 Inventor parts: python experiments/stress_test.py"""
import pathlib
import re
import sys
import tempfile

import cadquery as cq

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.setup import LONG_BORE_RATIO                        # noqa: E402
from stages.prepare import describe_faces, hole_diameter_mm     # noqa: E402


def check(step, numbers=None):
    """What the two checks say about the cylinders of a part (all of them, or those numbered)."""
    held = [f for f in describe_faces(str(step))["faces"]
            if f["type"] == "Cylinder" and (numbers is None or f["face"] in numbers)]
    if any(f["hole_length_mm"] > LONG_BORE_RATIO * hole_diameter_mm(f) for f in held):
        return "long_bore"
    return "accept" if all(f["full_ends"] for f in held) else "cut_hole"


def plate(height, y=0.0):          # 40 x 40 plate with an 8 mm hole through it
    return cq.Workplane().box(40, 40, height).cut(cq.Workplane().center(0, y).circle(4).extrude(height, both=True))


def web_cut():                     # part 1's fault: whole for 4 mm, then a web narrower than the hole
    web = cq.Workplane().box(6, 20, 20).translate((0, 0, 12))
    return cq.Workplane().box(40, 40, 4).union(web).cut(cq.Workplane().circle(4).extrude(30, both=True))


CASES = [("plain hole", plate(8), "accept"), ("long hole", plate(40), "long_bore"),
         ("breaks out of the side", plate(8, y=17), "cut_hole"), ("cut by a narrow web", web_cut(), "cut_hole")]

with tempfile.TemporaryDirectory() as tmp:
    for name, shape, want in CASES:
        step = pathlib.Path(tmp) / "case.step"
        cq.exporters.export(shape, str(step))
        got = check(step)
        print(f"{'ok   ' if got == want else 'WRONG'} {name:25s} want {want:10s} got {got}")

parts = sorted((ROOT / "inventor_rnd1_complete/original").glob("*/instructions.md"))
parts += sorted((ROOT / "runs/experiment_v3_1/inventor").glob("*/instructions.md"))
print("\nOld Inventor parts, held faces:")
for sheet in parts[:10]:
    table = re.search(r"## 4\..*?(?=\n## )", sheet.read_text(), re.S)[0]        # the constraint table
    numbers = [int(n) for n in re.findall(r"^\| (\d+) \|", table, re.M)]
    print(f"  {check(sheet.parent / 'part.step', numbers):10s} {sheet.parent.name}")
