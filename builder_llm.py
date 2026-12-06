# builder_llm.py
import re
import llm

# the Builder model for the active profile (see llm_config.json)
MODEL = llm.role_settings("builder")["model"]

SYSTEM = """You write CadQuery (Python) scripts for mechanical parts.
Rules:
- Units are millimeters. Use `import cadquery as cq` only; no other imports.
- Define parameters as named variables at the top.
- Build ONE single solid. Assign the final cq.Workplane to a variable named `result`.
- Do not call show_object, export, or print. Do not read or write files.
- Output only a Python code block, no explanation.

CadQuery API notes:
- Vectors are always one tuple argument: .translate((x, y, z)), never .translate(x, y, z).
- Rotate with .rotate((0, 0, 0), (0, 0, 1), angle_degrees).
- Boxes are centered on the origin by default. Pass centered=(False, False, False) to put a corner at the origin.
- Every added piece must overlap or touch the main body by at least 1 mm before .union(),
  otherwise the result has more than one solid.
- Place holes with .pushPoints([(x, y), ...]).hole(diameter) on a workplane on the target face.
- Workplane("P") puts local x and y on the named global axes, and extrudes along its normal:
  XY: x, y, normal +z.  YZ: y, z, normal +x.  ZX: z, x, normal +y.
  XZ: x, z, normal -y.  YX: y, x, normal -z.  ZY: z, y, normal -x.
  .extrude(d) goes d along the normal; .extrude(d, both=True) goes d each way.
- sortByArea does not exist."""

def generate(brief: str, temperature=0.2):
    r = llm.complete("builder", [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": brief}], temperature=temperature)
    m = re.search(r"```(?:python)?\n(.*?)```", r.text, re.S)
    code = m.group(1) if m else r.text
    return code, r              # r carries token counts, time and cost
