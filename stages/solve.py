"""Solve's helpers: run the solver on the deck setup prepared, and read the metrics from its output.

    record = solve_deck(setup_dir, workdir, threads=4)       # also saved as <workdir>/sim_record.json

The solver is torch-fem on the CPU. torch has its own environment, so it runs as harnesses/solver_harness.py under
MECH_LLM_SOLVER_PYTHON (default ~/tfem-env/bin/python, or the campaign's own python when there is no tfem-env).
"""
import contextlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

from core import runlog
from core.processes import HARNESS_DIR, check_stopped, run_process
from stages.prepare import PREPARED

DECK_FILES = ("mesh.msh", "job.inp", "job.nodes.npz", "job.spec.json")      # what a solve needs of the preparation


GB_PER_MILLION_NODES = 16.0     # RAM of a solve: 15 to 16 measured near 1 million nodes (peak_gb in sim_record.json)
SOLVE_RAM_GB = 40.0             # what the solves running at once may take together (this machine has 48 GB)
_solving, _ram = [], threading.Condition()      # the estimates of the running solves


@contextlib.contextmanager
def reserved_ram(gb):
    """Wait until `gb` fits beside the running solves. A solve larger than SOLVE_RAM_GB runs alone."""
    with _ram:
        while _solving and sum(_solving) + gb > SOLVE_RAM_GB:
            check_stopped()
            _ram.wait(1.0)
        _solving.append(gb)
    try:
        yield
    finally:
        with _ram:
            _solving.remove(gb)
            _ram.notify_all()


def solver_python():
    """MECH_LLM_SOLVER_PYTHON if set, else tfem-env's python, else (no tfem-env) the python running the campaign."""
    chosen = os.environ.get("MECH_LLM_SOLVER_PYTHON")
    if chosen:
        return os.path.expanduser(chosen)
    own = os.path.expanduser("~/tfem-env/bin/python")
    return own if os.path.isfile(own) else sys.executable


def run_cpu(inp_path, *, timeout_s, threads):
    """Solve a deck. Returns {"ok", "solve_s", "peak_gb", "npz_path" or "error"}."""
    inp = pathlib.Path(inp_path).resolve()
    out = inp.with_suffix(".solve.npz")
    out.unlink(missing_ok=True)
    t0, error, peak_gb = time.time(), None, None
    try:
        p = run_process([solver_python(), str(HARNESS_DIR / "solver_harness.py"), str(inp), str(out), str(threads)],
                        role="solve", threads=threads, timeout_s=timeout_s)
        if p.returncode != 0 or not out.is_file():
            error = p.stderr.strip()[-600:] or f"exit code {p.returncode}"
        else:
            with contextlib.suppress(ValueError, IndexError, AttributeError):
                peak_gb = json.loads(p.stdout.strip().splitlines()[-1]).get("peak_gb")
    except subprocess.TimeoutExpired:
        error = f"timeout after {timeout_s}s"
    except OSError as e:
        error = f"cannot start {solver_python()}: {e}"
    result = {"ok": error is None, "solve_s": round(time.time() - t0, 2), "peak_gb": peak_gb}
    return {**result, "error": error} if error else {**result, "npz_path": str(out)}


def solve_metrics(npz_path, nodes_path, material, cad_volume_mm3, load_force_n, stress_radius_mm):
    """{"ok", "metrics", "warnings"} or {"ok": False, "error"} from the solver's output."""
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

    estimate = round(record["mesh"]["n_nodes"] * GB_PER_MILLION_NODES / 1e6, 2)
    t0 = time.time()
    with reserved_ram(estimate):
        waited = round(time.time() - t0, 1)
        s = run_cpu(workdir / "job.inp", timeout_s=timeout_s, threads=threads)
    record["solver_memory"] = {"estimate_gb": estimate, "peak_gb": s["peak_gb"], "waited_s": waited}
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


# ---------------- stress and displacement math ----------------
def von_mises(s):
    """s has columns sxx, syy, szz and the three shears (their order does not matter)."""
    sxx, syy, szz, s1, s2, s3 = s.T
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                   + 3 * (s1 ** 2 + s2 ** 2 + s3 ** 2))


def near_points(xyz, targets, radius, chunk=2000):
    """True for each point of xyz closer than `radius` to any target point."""
    near = np.zeros(len(xyz), dtype=bool)
    lo, hi = targets.min(axis=0) - radius, targets.max(axis=0) + radius
    cand = np.flatnonzero(((xyz >= lo) & (xyz <= hi)).all(axis=1))
    for k in range(0, len(cand), chunk):
        idx = cand[k:k + chunk]
        p = xyz[idx]
        t = targets[((targets >= p.min(axis=0) - radius) & (targets <= p.max(axis=0) + radius)).all(axis=1)]
        if len(t):
            d2 = ((p[:, None, :] - t[None, :, :]) ** 2).sum(axis=2)
            near[idx] = (d2 < radius ** 2).any(axis=1)
    return near


def metrics_from_fields(u_all, u_load, reaction, ip_stress, node_ids, node_stress, nodes_path,
                        material, cad_volume_mm3, load_force_n, singular_radius_mm=3.0, eq_tol=1e-3):
    """Metrics and checks from a solve's results.
    u_all, u_load: displacement of every node and of the load nodes (n x 3). reaction: total support
    force (3). ip_stress: stress at the integration points (m x 6). node_ids, node_stress: stress at
    the nodes (n, n x 6). Stress columns: the three normal components, then the three shears."""
    F = np.array(load_force_n, dtype=float)
    F_mag = np.linalg.norm(F)

    # Equilibrium comes first: if the support reactions do not cancel the applied
    # force, none of the other numbers can be trusted. "not <=" also catches NaN.
    rf = np.array(reaction, dtype=float)
    residual = np.linalg.norm(rf + F) / F_mag
    if not residual <= eq_tol:
        return {"ok": False, "error": f"equilibrium check failed: residual {residual:.2e} exceeds {eq_tol}; "
                                      f"applied {F.tolist()} N, support reaction {rf.tolist()} N. "
                                      "Check that the supports block every direction the load acts in."}

    # Largest movement of any node (columns: node id, ux, uy, uz).
    if not np.isfinite(u_all).all():
        return {"ok": False, "error": "displacements contain NaN or infinity"}
    max_disp = np.linalg.norm(u_all, axis=1).max()

    # Stiffness: force divided by how far the load face moves ALONG the force.
    delta = (u_load @ (F / F_mag)).mean()            # average over the load face's nodes
    stiffness = F_mag / delta if delta > 0 else None

    # Spread of integration-point stresses (columns: elem, point, sxx..syz).
    p99 = np.percentile(von_mises(ip_stress), 99)

    # Nodal stresses. A held face produces a stress singularity along its boundary:
    # the value there grows without limit as the mesh is refined. The design stress
    # is therefore the largest value at least singular_radius_mm from every support
    # node. The distance is in mm, so it is the same at every mesh fidelity.
    ids, stress = node_ids, node_stress
    if not len(ids):
        return {"ok": False, "error": "no nodal stresses in the results"}
    n = np.load(nodes_path)
    row = {int(i): k for k, i in enumerate(n["ids"])}
    xyz = n["xyz"][[row[int(i)] for i in ids]]
    support = n["xyz"][[row[int(i)] for i in n["support"]]]
    vm = von_mises(stress)
    if not np.isfinite(vm).all():
        return {"ok": False, "error": "stresses contain NaN or infinity"}
    keep = ~near_points(xyz, support, singular_radius_mm) if singular_radius_mm > 0 else np.ones(len(vm), bool)
    if not keep.any():
        return {"ok": False, "error": f"every node is within {singular_radius_mm} mm of a support; "
                                      "no region is left to evaluate stress"}
    peak = vm.max()
    design = vm[keep].max()
    if not design > 0:
        return {"ok": False, "error": "design stress is zero"}
    excluded = 1 - keep.mean()

    warnings = []
    if excluded > 0.5:
        warnings.append(f"{excluded:.0%} of nodes lie within {singular_radius_mm} mm of a support")
    if peak > 2 * design:
        warnings.append(f"peak stress next to a support is {peak / design:.1f}x the design stress")

    return {"ok": True, "warnings": warnings,
            "metrics": {
                "mass_t": cad_volume_mm3 * material["density_t_mm3"],
                "max_disp_mm": float(max_disp),
                "stiffness_n_per_mm": None if stiffness is None else float(stiffness),
                "peak_stress_mpa": float(peak),
                "design_stress_mpa": float(design),
                "stress_p99_mpa": float(p99),
                "excluded_node_fraction": float(excluded),
                "safety_factor": float(material["yield_mpa"] / design),
                "equilibrium_residual": float(residual)}}
