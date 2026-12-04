# inp_writer.py
import json, pathlib
from runner import run_harness

def write_inp(msh_path, inp_path, support_faces, load_faces, load_force_n,
              material, support_dofs=(1, 2, 3), timeout_s=60):
    inp_path = pathlib.Path(inp_path)

    # The inputs are saved as JSON because there are too many to pass
    # on the command line.
    spec = {"support_faces": list(support_faces), "load_faces": list(load_faces),
            "load_force_n": list(load_force_n), "material": material,
            "support_dofs": list(support_dofs)}
    spec_path = inp_path.with_suffix(".spec.json")
    spec_path.write_text(json.dumps(spec))

    # Runs harnesses/inp_harness.py (the name must match "inp" + "_harness.py").
    r = run_harness("inp", [msh_path, inp_path, spec_path], timeout_s)
    if not r["ok"]:
        return {"ok": False, "stage": "inp", "error": r["error"]}
    return {"ok": True, "stage": "inp", **r["data"]}