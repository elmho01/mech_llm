"""Writes the CalculiX input deck for a mesh, with the support and load faces chosen for it."""
import json
import pathlib

from runner import run_harness


def write_inp(msh_path, inp_path, support_faces, load_faces, load_force_n,
              material, support_dofs=(1, 2, 3), timeout_s=60):
    inp_path = pathlib.Path(inp_path)

    # the inputs go to the harness as a JSON file: there are too many for the command line
    spec = {"support_faces": list(support_faces), "load_faces": list(load_faces),
            "load_force_n": list(load_force_n), "material": material, "support_dofs": list(support_dofs)}
    spec_path = inp_path.with_suffix(".spec.json")
    spec_path.write_text(json.dumps(spec))

    r = run_harness("inp", [msh_path, inp_path, spec_path], timeout_s)     # harnesses/inp_harness.py
    if not r["ok"]:
        return {"ok": False, "stage": "inp", "error": r["error"]}
    return {"ok": True, "stage": "inp", **r["data"]}
