"""The stage tools that run in a subprocess (processes.run_harness): build a CadQuery script and gate its shape, list the
faces of a STEP file, and write the input deck of a mesh with the chosen support and load faces."""
import json
import pathlib

from core.processes import run_harness


def build(script_path, step_path, timeout_s=60):
    """Run the script and check the shape: valid, exactly one solid, positive volume.

    Returns {"ok", "stage": "script" | "gate", ...}; "problems" lists what the gate found."""
    r = run_harness("cad", [script_path, step_path], timeout_s)
    if not r["ok"]:
        return {"ok": False, "stage": "script", "error": r["error"]}
    info = r["data"]
    problems = []
    if not info["valid"]:
        problems.append("shape failed isValid()")
    if info["n_solids"] != 1:
        problems.append(f"expected 1 solid, got {info['n_solids']}")
    if info["volume_mm3"] <= 0:
        problems.append("non-positive volume")
    return {"ok": not problems, "stage": "gate", "problems": problems, **info}


def describe_faces(step_path, timeout_s=60):
    r = run_harness("faces", [step_path], timeout_s)
    if not r["ok"]:
        return {"ok": False, "error": r["error"]}
    return {"ok": True, "faces": r["data"]}


def write_inp(msh_path, inp_path, support_faces, load_faces, load_force_n,
              material, support_dofs=(1, 2, 3), timeout_s=60, load_point=None, load_patch_radius_mm=None):
    inp_path = pathlib.Path(inp_path)

    # the inputs go to the harness as a JSON file: there are too many for the command line
    spec = {"support_faces": list(support_faces), "load_faces": list(load_faces),
            "load_force_n": list(load_force_n), "material": material, "support_dofs": list(support_dofs),
            "load_point": load_point, "load_patch_radius_mm": load_patch_radius_mm}
    spec_path = inp_path.with_suffix(".spec.json")
    spec_path.write_text(json.dumps(spec))

    r = run_harness("inp", [msh_path, inp_path, spec_path], timeout_s)     # harnesses/inp_harness.py
    if not r["ok"]:
        return {"ok": False, "stage": "inp", "error": r["error"]}
    return {"ok": True, "stage": "inp", **r["data"]}
