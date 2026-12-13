"""One simulation of one part: mesh, CalculiX input deck, solve (GPU or CalculiX), metrics.

run_simulation() never raises for a bad input or a failed stage: it returns a record with status "failed", the
stage that failed and the reason, so the agent that made the inputs can read what was wrong."""
import json
import pathlib

import ledger
from faces import describe_faces
from gpu_solver import gpu_metrics, large_mesh, llm_control, node_count, run_gpu, use_gpu
from inp_writer import write_inp
from mesh_tool import FIDELITY, MAX_NODES, mesh
from results import compute_metrics
from solver import run_ccx

# Material properties in mm / N / MPa units. These are generic placeholder
# values, so confirm them before trusting any stress result.
#   E_mpa          stiffness (Young's modulus)
#   nu             Poisson's ratio
#   density_t_mm3  density in tonnes per mm^3 (steel 7850 kg/m^3 = 7.85e-9)
#   yield_mpa      stress at which the material starts to deform permanently
MATERIALS = {
    "steel_generic": {"E_mpa": 210000.0, "nu": 0.30,
                      "density_t_mm3": 7.85e-9, "yield_mpa": 250.0},
    "aluminum_6061": {"E_mpa": 68900.0, "nu": 0.33,
                      "density_t_mm3": 2.70e-9, "yield_mpa": 276.0},
}
REQUIRED_MATERIAL_KEYS = {"E_mpa", "nu", "density_t_mm3", "yield_mpa"}

# Stress next to a held face is not used for the safety factor (it is a singularity). The
# distance ignored is, unless given, SINGULAR_FACTOR times the radius of the largest support
# hole, and SINGULAR_DEFAULT_MM when no support face is a hole. The factor is a starting value
# that has not been checked against the reference parts.
SINGULAR_FACTOR = 1.5
SINGULAR_DEFAULT_MM = 3.0


def hole_diameter_mm(face):
    """Diameter of a cylinder face from its bounding box: the mean of the two extents closest
    in size. A face that is only part of a bore can give too small a value."""
    e = sorted(face["extent_mm"])
    a, b = min(((e[0], e[1]), (e[1], e[2])), key=lambda p: p[1] - p[0])
    return (a + b) / 2


def auto_singular_radius(faces, support_faces, factor=SINGULAR_FACTOR):
    """(radius in mm, basis) with basis "hole" or "default"."""
    chosen = set(support_faces)
    d = [hole_diameter_mm(f) for f in faces if f["face"] in chosen and f["type"] == "Cylinder"]
    if not d:
        return SINGULAR_DEFAULT_MM, "default"
    return round(factor * max(d) / 2, 3), "hole"


def _finish(record, workdir):
    """Save the record next to the design's files, like repair_loop does, and hand it back."""
    (workdir / "sim_record.json").write_text(json.dumps(record, indent=2))
    return record


def _fail(record, workdir, stage, error):
    record.update(status="failed", stage=stage, error=error)
    return _finish(record, workdir)


class _Failed(Exception):
    """A stage failed: carries the stage name and the reason for the failure record."""

    def __init__(self, stage, error):
        super().__init__(error)
        self.stage, self.error = stage, error


def _new_record(step, support_faces, load_faces, load_force_n, support_dofs, material, fidelity, singular_radius_mm):
    """The result record, filled in as the stages run. The inputs are echoed so every run can be reproduced."""
    return {
        "status": "failed", "stage": None, "error": None,
        "inputs": {"step_path": str(step), "support_faces": list(support_faces or []),
                   "load_faces": list(load_faces or []),
                   "load_force_n": list(load_force_n or []),
                   "support_dofs": list(support_dofs), "material": material,
                   "fidelity": fidelity, "singular_radius_mm": singular_radius_mm,
                   "singular_radius_basis": "given" if singular_radius_mm is not None else None},
        "mesh": None,
        "solver_status": "not_run",
        "metrics": {"mass_t": None, "max_disp_mm": None, "stiffness_n_per_mm": None,
                    "peak_stress_mpa": None, "design_stress_mpa": None, "safety_factor": None,
                    "singular_radius_mm": None},
        "warnings": [],
        "cost": {"mesh_s": None},
    }


# ---------------- the stages: each raises _Failed ----------------
def _check_inputs(material, support_faces, load_faces, load_force_n, support_dofs, fidelity):
    """The material as a dict, or _Failed for an input the agent that made it can fix."""
    mat = MATERIALS.get(material) if isinstance(material, str) else material
    if not isinstance(mat, dict) or not REQUIRED_MATERIAL_KEYS <= set(mat):
        raise _Failed("inputs", f"unknown or incomplete material: {material!r}")
    if not support_faces:
        raise _Failed("inputs", "support_faces is empty: the part would be free to fly away")
    if not load_faces:
        raise _Failed("inputs", "load_faces is empty")
    if len(load_force_n) != 3 or all(f == 0 for f in load_force_n):
        raise _Failed("inputs", "load_force_n must be (fx, fy, fz) with a non-zero force")
    if not set(support_dofs) <= {1, 2, 3} or not support_dofs:
        raise _Failed("inputs", "support_dofs must be a subset of 1, 2, 3")
    if fidelity not in FIDELITY:
        raise _Failed("inputs", f"fidelity must be one of {list(FIDELITY)}")
    return mat


def _check_faces(step, support_faces, load_faces, record):
    """The part's face table, or _Failed when a chosen face does not exist or is both support and load."""
    listed = describe_faces(step)
    if not listed["ok"]:
        raise _Failed("faces", listed["error"])
    known = {x["face"] for x in listed["faces"]}
    unknown = (set(support_faces) | set(load_faces)) - known
    if unknown:
        raise _Failed("inputs", f"unknown face numbers {sorted(unknown)}; this part has faces {sorted(known)}")
    record["faces"] = listed["faces"]
    both = set(support_faces) & set(load_faces)
    if both:
        raise _Failed("inputs", f"faces {sorted(both)} are listed as both support and load")
    return listed["faces"]


def _settle_singular_radius(record, faces, support_faces, singular_radius_mm, singular_factor, max_nodes):
    """The radius around the supports whose stress is ignored, from the support faces unless given. It is
    recorded with its basis."""
    if singular_radius_mm is None:
        singular_radius_mm, basis = auto_singular_radius(faces, support_faces, singular_factor)
    else:
        basis = "given"
    record["inputs"].update(singular_radius_mm=singular_radius_mm, singular_radius_basis=basis, max_nodes=max_nodes)
    record["metrics"]["singular_radius_mm"] = singular_radius_mm
    return singular_radius_mm


def _mesh_stage(record, step, workdir, fidelity, cad_volume_mm3, timeout_s, max_nodes):
    r = mesh(step, workdir / "mesh.msh", fidelity=fidelity, cad_volume_mm3=cad_volume_mm3, timeout_s=timeout_s,
             max_nodes=max_nodes)
    record["mesh"] = r
    record["cost"]["mesh_s"] = r.get("mesh_s")
    ledger.record_tool("mesh", r.get("mesh_s"), ok=r["ok"])
    if not r["ok"]:
        raise _Failed("mesh", r.get("error") or "; ".join(r["problems"]))


def _inp_stage(record, workdir, support_faces, load_faces, load_force_n, mat, support_dofs, timeout_s):
    """Write the CalculiX input file. Returns what the writer reported (the nodes file among it)."""
    w = write_inp(workdir / "mesh.msh", workdir / "job.inp", support_faces, load_faces, load_force_n, mat,
                  support_dofs, timeout_s)
    record["inp"] = w
    if not w["ok"]:
        raise _Failed("inp", w["error"])
    moved = w["load_moved_fraction"]
    if moved > 0.25:
        raise _Failed("inp", f"{moved:.0%} of the load area touches the supports; "
                             "choose load faces away from the supports")
    if moved > 0:
        record["warnings"].append(f"{moved:.1%} of the load moved off nodes shared with a support")
    return w


def _try_gpu(record, inp, timeout_s, solver_threads):
    """Solve on the GPU. Returns the result, or None when it failed and CalculiX should solve instead."""
    gpu = run_gpu(inp, timeout_s=timeout_s, n_cpus=solver_threads)
    ledger.record_tool("solve", gpu["solve_s"], cores=solver_threads, ok=gpu["ok"], gpu=True)
    record["cost"]["gpu_wait_s"] = gpu["wait_s"]
    if gpu["ok"]:
        return gpu
    record["cost"]["gpu_failed_s"] = gpu["solve_s"]
    if llm_control():                      # the LLM decides what to do about it
        record["solver"], record["solver_status"] = "torch-fem GPU", "failed"
        raise _Failed("solve", f"GPU solve failed: {gpu['error']}")
    record["warnings"].append(f"GPU solve failed, solved with CalculiX instead: {gpu['error']}")
    return None


def _solve_stage(record, workdir, device, timeout_s, solver_threads):
    """Run the solver, on the GPU (gpu_solver.py). If that fails, the GPU is switched off, or this launch was
    sent to the CPU, CalculiX solves. A large mesh sent to the CPU waits for the GPU instead: its size is only
    known now. Returns (solver result, True when the GPU solved)."""
    inp = workdir / "job.inp"
    if use_gpu() and device == "cpu" and large_mesh(inp):
        device = "gpu"
        record["warnings"].append(f"{node_count(inp)} nodes is too large for the CPU: solved on the GPU")
    gpu = _try_gpu(record, inp, timeout_s, solver_threads) if use_gpu() and device != "cpu" else None
    if gpu:
        s = gpu
    else:
        s = run_ccx(inp, timeout_s=timeout_s, n_cpus=solver_threads)
        ledger.record_tool("solve", s.get("solve_s"), cores=solver_threads, ok=s["ok"])
    record["solver"] = "torch-fem GPU" if gpu else "CalculiX"
    record["cost"]["solve_s"] = s.get("solve_s")
    if not s["ok"]:
        record["solver_status"] = "failed"
        raise _Failed("solve", s["error"])
    record["solver_status"] = "finished"
    return s, bool(gpu)


def _metrics_stage(record, s, on_gpu, w, mat, cad_volume_mm3, load_force_n, singular_radius_mm):
    """Read the solver's output into the record's metrics."""
    if on_gpu:
        res = gpu_metrics(s["npz_path"], w["nodes_path"], mat, cad_volume_mm3, load_force_n, singular_radius_mm)
    else:
        res = compute_metrics(s["dat_path"], s["frd_path"], w["nodes_path"], mat, cad_volume_mm3,
                              load_force_n, singular_radius_mm)
    if not res["ok"]:
        raise _Failed("results", res["error"])
    record["metrics"].update(res["metrics"])      # fills in the empty metric slots
    record["warnings"] += res["warnings"]


def run_simulation(
    step_path,                  # the CAD file from cad_tool.build()
    cad_volume_mm3,             # the volume build() reported, for the mesh check
    support_faces,              # face numbers held in place, e.g. [9, 10]
    load_faces,                 # face numbers the force acts on, e.g. [6]
    load_force_n,               # total force (fx, fy, fz) in newtons
    material="steel_generic",   # a key in MATERIALS, or a dict with the same fields
    support_dofs=(1, 2, 3),     # directions blocked on supports: 1=x, 2=y, 3=z
    fidelity="coarse",          # "coarse", "medium" or "fine"
    workdir=None,               # output folder; default sits next to the STEP file
    timeout_s=120,              # time limit for each stage
    singular_radius_mm=None,    # stress closer than this to a support is not used for safety factor;
                                # None: singular_factor x the largest support hole radius, else 3 mm
    singular_factor=SINGULAR_FACTOR,
    max_nodes=MAX_NODES,        # a mesh with more nodes is not solved (None: no limit)
    solver_threads=1,           # CPU threads the solver may use; counted as cores in the ledger
    device="gpu",               # "cpu": solve with CalculiX and leave the GPU alone
):
    """Mesh, solve and measure one part. Returns the record (also saved as <workdir>/sim_record.json)."""
    step = pathlib.Path(step_path)
    workdir = pathlib.Path(workdir) if workdir else step.parent / f"{step.stem}_sim"
    workdir.mkdir(parents=True, exist_ok=True)
    record = _new_record(step, support_faces, load_faces, load_force_n, support_dofs, material, fidelity,
                         singular_radius_mm)
    try:
        mat = _check_inputs(material, support_faces, load_faces, load_force_n, support_dofs, fidelity)
        faces = _check_faces(step, support_faces, load_faces, record)
        singular_radius_mm = _settle_singular_radius(record, faces, support_faces, singular_radius_mm,
                                                     singular_factor, max_nodes)
        _mesh_stage(record, step, workdir, fidelity, cad_volume_mm3, timeout_s, max_nodes)
        w = _inp_stage(record, workdir, support_faces, load_faces, load_force_n, mat, support_dofs, timeout_s)
        s, on_gpu = _solve_stage(record, workdir, device, timeout_s, solver_threads)
        _metrics_stage(record, s, on_gpu, w, mat, cad_volume_mm3, load_force_n, singular_radius_mm)
    except _Failed as e:
        return _fail(record, workdir, e.stage, e.error)
    record.update(status="success", stage="results")      # every stage passed
    return _finish(record, workdir)
