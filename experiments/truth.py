"""The test prompts and the true values, for the experiments. Both files are in ../answers, outside the repository on
purpose. Standard library only, so the notebook can import it.

    load_prompts()                  {case name such as "test1.full": request text}
    load_truth()                    {test name such as "test1": its true values}
    answer(truth, part, field)      the correct reply to an --active question
"""
import csv
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent
ANSWERS = REPO.parent / "answers"
TEMPLATE = "experiments/templates/true_values.json"

SCORED = ["envelope", "load", "material", "max_disp_mm", "max_mass_g", "min_safety_factor", "priorities"]
NUMBERS = ["load_n", "max_disp_mm", "max_mass_g", "min_safety_factor"]


def load_prompts():
    prompts = {}
    for block in (ANSWERS / "prompts.txt").read_text().split("=== ")[1:]:
        name, text = block.split(" ===", 1)
        prompts[name] = text.strip()
    return prompts


def material_names():
    with open(REPO / "settings/materials.csv", newline="") as f:
        return [row["name"] for row in csv.DictReader(f)]


def load_truth():
    """Stops with the reason when a value is missing, so nothing is scored against a blank."""
    path = ANSWERS / "true_values.json"
    if not path.exists():
        raise SystemExit(f"no true values: {path} does not exist (template: {TEMPLATE})")
    truth = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")}
    materials = material_names()
    for name, t in truth.items():
        bad = [k for k in NUMBERS if not t.get(k, 0) > 0]
        if len(t.get("envelope_mm", [])) != 3 or not all(x > 0 for x in t["envelope_mm"]):
            bad.append("envelope_mm")
        if t.get("material") not in materials:
            bad.append("material")
        if t.get("priority") not in ("mass", "stiffness"):
            bad.append("priority")
        bad += [f"replies.{k}" for k, v in t.get("replies", {}).items() if not v.strip()]
        if bad:
            raise SystemExit(f"{path}: {name}: fill in {', '.join(bad)}")
    return truth


def answer(truth, part, field):
    """"" when there is no reply for the field, which keeps the assumed value."""
    t = truth.get(part)
    if t is None:
        return ""
    if field in t.get("replies", {}):
        return t["replies"][field]
    replies = {"material": t["material"],
               "max_disp_mm": f"deflection at most {t['max_disp_mm']} mm",
               "max_mass_g": f"mass at most {t['max_mass_g']} g",
               "min_safety_factor": f"safety factor at least {t['min_safety_factor']}",
               "priorities": "low mass matters more than extra stiffness" if t["priority"] == "mass"
                             else "stiffness matters more than low mass"}
    return replies.get(field, "")
