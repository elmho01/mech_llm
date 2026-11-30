# builder_llm.py
import re
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = "qwen3.8:27b"   # exactly as shown by `ollama list`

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
- sortByArea does not exist."""

def generate(brief: str, temperature=0.2):
    r = client.chat.completions.create(
        model=MODEL, temperature=temperature,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": brief}])
    text = r.choices[0].message.content
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    code = m.group(1) if m else text
    return code, r.usage            # usage gives token counts for the cost log
