"""Runs a script from harnesses/ in its own process and returns the JSON it prints on its last line."""
import json
import pathlib
import subprocess
import sys

HARNESS_DIR = pathlib.Path(__file__).parent / "harnesses"


def run_harness(name, args, timeout_s=60):
    """Run harnesses/<name>_harness.py. Returns {"ok": True, "data": ...} or {"ok": False, "error": ...}."""
    script = HARNESS_DIR / f"{name}_harness.py"
    try:
        p = subprocess.run([sys.executable, str(script), *map(str, args)],
                           capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout_s}s"}
    if p.returncode != 0:
        return {"ok": False, "error": p.stderr.strip()[-1500:] or f"exit code {p.returncode}"}
    return {"ok": True, "data": json.loads(p.stdout.strip().splitlines()[-1])}
