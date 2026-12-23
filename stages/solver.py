"""Solve a deck with torch-fem on the CPU. Meshing and matrix assembly are on the CPU too.

    run_cpu(inp_path, timeout_s=300, n_cpus=4)   solve job.inp, with n_cpus threads
    solve_metrics(...)                           the metrics of a solve's .npz file

torch lives in its own environment, so the solve is a subprocess (harnesses/solver_harness.py). Which python runs
it: MECH_LLM_SOLVER_PYTHON, else MECH_LLM_GPU_PYTHON (the old name), else ~/tfem-env/bin/python.

The solver used to have a GPU path as well. It was never faster than the CPU's multigrid solve and is removed;
claude/gpu_solver_test.md in the project keeps the measurements.
"""
import json
import os
import pathlib
import subprocess
import time

import numpy as np

from core.runner import run_process
from stages.results import metrics_from_fields

HARNESS = pathlib.Path(__file__).parent.parent / "harnesses" / "solver_harness.py"


def solver_python():
    """The python that has torch and torch-fem."""
    env = os.environ.get("MECH_LLM_SOLVER_PYTHON") or os.environ.get("MECH_LLM_GPU_PYTHON", "~/tfem-env/bin/python")
    return os.path.expanduser(env)


def run_cpu(inp_path, timeout_s=300, n_cpus=4):
    """Solve on the CPU with n_cpus threads. Returns {"ok": True, "npz_path", "solve_s"} or
    {"ok": False, "error", "solve_s"}."""
    inp = pathlib.Path(inp_path).resolve()
    out = inp.with_suffix(".solve.npz")
    out.unlink(missing_ok=True)
    t0, error = time.time(), None
    try:
        p = run_process([solver_python(), str(HARNESS), str(inp), str(out), str(n_cpus)],
                        role="solve", threads=n_cpus, timeout_s=timeout_s)
        if p.returncode != 0 or not out.is_file():
            error = p.stderr.strip()[-600:] or f"exit code {p.returncode}"
    except subprocess.TimeoutExpired:
        error = f"timeout after {timeout_s}s"
    except OSError as e:
        error = f"cannot start {solver_python()}: {e}"
    solve_s = round(time.time() - t0, 2)
    if error:
        return {"ok": False, "stage": "solve", "error": error, "solve_s": solve_s}
    return {"ok": True, "stage": "solve", "npz_path": str(out), "solve_s": solve_s}


def solve_metrics(npz_path, nodes_path, material, cad_volume_mm3, load_force_n,
                  singular_radius_mm=3.0, eq_tol=1e-3):
    """Metrics and checks (results.metrics_from_fields) from a solve's .npz file."""
    with np.load(npz_path) as d:
        return metrics_from_fields(d["u"], d["u_load"], d["reaction"], d["ip_stress"],
                                   d["node_ids"], d["node_stress"], nodes_path, material,
                                   cad_volume_mm3, load_force_n, singular_radius_mm, eq_tol)
