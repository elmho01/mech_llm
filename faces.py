# faces.py
import subprocess, sys, json, pathlib, textwrap
from runner import run_harness

def describe_faces(step_path, timeout_s=60):
    r = run_harness("faces", [step_path], timeout_s)
    if not r["ok"]:
        return {"ok": False, "error": r["error"]}
    return {"ok": True, "faces": r["data"]}