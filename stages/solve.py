"""Solve's helpers: run the solver on the deck setup prepared, and read the metrics from its output.

    record = solve_deck(setup_dir, workdir, threads=4)       # also saved as <workdir>/sim_record.json

The solver is torch-fem on the CPU. torch has its own environment, so it runs as harnesses/solver_harness.py under
MECH_LLM_SOLVER_PYTHON (default ~/tfem-env/bin/python).
"""
import json
import os
import pathlib
import shutil
import subprocess
import time

import numpy as np

from core import runlog
from core.processes import HARNESS_DIR, run_process
from core.results import metrics_from_fields
from stages.prepare import PREPARED

DECK_FILES = ("mesh.msh", "job.inp", "job.nodes.npz", "job.spec.json")      # what a solve needs of the preparation


def solver_python():
    return os.path.expanduser(os.environ.get("MECH_LLM_SOLVER_PYTHON", "~/tfem-env/bin/python"))


def run_cpu(inp_path, *, timeout_s, threads):
    """Solve a deck. Returns {"ok", "solve_s", "npz_path" or "error"}."""
    inp = pathlib.Path(inp_path).resolve()
    out = inp.with_suffix(".solve.npz")
    out.unlink(missing_ok=True)
    t0, error = time.time(), None
    try:
        p = run_process([solver_python(), str(HARNESS_DIR / "solver_harness.py"), str(inp), str(out), str(threads)],
                        role="solve", threads=threads, timeout_s=timeout_s)
        if p.returncode != 0 or not out.is_file():
            error = p.stderr.strip()[-600:] or f"exit code {p.returncode}"
    except subprocess.TimeoutExpired:
        error = f"timeout after {timeout_s}s"
    except OSError as e:
        error = f"cannot start {solver_python()}: {e}"
    result = {"ok": error is None, "solve_s": round(time.time() - t0, 2)}
    return {**result, "error": error} if error else {**result, "npz_path": str(out)}


def solve_metrics(npz_path, nodes_path, material, cad_volume_mm3, load_force_n, stress_radius_mm):
    """{"ok", "metrics", "warnings"} or {"ok": False, "error"} from the solver's output (core/results.py)."""
    with np.load(npz_path) as d:
        return metrics_from_fields(d["u"], d["u_load"], d["reaction"], d["ip_stress"], d["node_ids"],
                                   d["node_stress"], nodes_path, material, cad_volume_mm3, load_force_n,
                                   stress_radius_mm)


def _link(src, dst):
    try:
        os.link(src, dst)               # no second copy of a large deck
    except OSError:
        shutil.copy2(src, dst)


def solve_deck(setup_dir, workdir, *, timeout_s=300, threads=1):
    """Solve what setup prepared in setup_dir. The deck is linked into workdir, so each solve has a folder with
    everything in it. Returns the finished record, with status "failed" and the reason when the solver or the checks on
    its output fail."""
    setup_dir, workdir = pathlib.Path(setup_dir), pathlib.Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    data = json.loads((setup_dir / PREPARED).read_text())
    record = data["record"]
    for name in DECK_FILES:
        _link(setup_dir / data["folder"] / name, workdir / name)
    nodes_path = str(workdir / "job.nodes.npz")
    record["inp"]["nodes_path"] = nodes_path
    record["solver"] = "torch-fem CPU"

    s = run_cpu(workdir / "job.inp", timeout_s=timeout_s, threads=threads)
    record["cost"]["solve_s"] = s["solve_s"]
    record["solver_status"] = "finished" if s["ok"] else "failed"
    if not s["ok"]:
        return _save(record, workdir, "solve", s["error"])
    res = solve_metrics(s["npz_path"], nodes_path, data["material"], data["cad_volume_mm3"],
                        record["inputs"]["load_force_n"], record["inputs"]["singular_radius_mm"])
    if not res["ok"]:
        return _save(record, workdir, "results", res["error"])
    record["metrics"].update(res["metrics"])
    record["warnings"] += res["warnings"]
    return _save(record, workdir, "results")


def _save(record, workdir, stage, error=None):
    record.update(status="failed" if error else "success", stage=stage, error=error)
    runlog.write("simulation", workdir=str(workdir), sim_stage=stage, **{k: record.get(k) for k in (
        "status", "error", "inputs", "mesh", "solver", "solver_status", "metrics", "warnings")})
    (workdir / "sim_record.json").write_text(json.dumps(record, indent=2))
    return record
