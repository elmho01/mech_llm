"""Runs a CadQuery script in a subprocess, writes its STEP file and gates the shape."""
from runner import run_harness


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
