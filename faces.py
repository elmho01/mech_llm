"""Lists the faces of a STEP file (id, area, centre, normal) in a subprocess."""
from runner import run_harness


def describe_faces(step_path, timeout_s=60):
    r = run_harness("faces", [step_path], timeout_s)
    if not r["ok"]:
        return {"ok": False, "error": r["error"]}
    return {"ok": True, "faces": r["data"]}
