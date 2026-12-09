# sim_job.py
import json, pathlib
import ledger
from mesh_tool import mesh, FIDELITY, MAX_NODES
from faces import describe_faces
from inp_writer import write_inp
from solver import run_ccx
from gpu_solver import use_gpu, run_gpu, gpu_metrics, llm_control, large_mesh, node_count
from results import compute_metrics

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
    # Save the record next to the design's files, like repair_loop does,
    # then hand it back to the caller.
    (workdir / "sim_record.json").write_text(json.dumps(record, indent=2))
    return record


def _fail(record, workdir, stage, error):
    record.update(status="failed", stage=stage, error=error)
    return _finish(record, workdir)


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
    step = pathlib.Path(step_path)
    workdir = pathlib.Path(workdir) if workdir else step.parent / f"{step.stem}_sim"
    workdir.mkdir(parents=True, exist_ok=True)

    # The result record: filled in as stages run. Solver fields stay empty
    # until we build the solver stage. Inputs are echoed back so every run
    # can be reproduced from its record.
    record = {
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

    # --- Check the inputs. A bad input returns a failure record
    # (not an exception) so the agent that made it can read the reason.
    mat = MATERIALS.get(material) if isinstance(material, str) else material
    if not isinstance(mat, dict) or not REQUIRED_MATERIAL_KEYS <= set(mat):
        return _fail(record, workdir, "inputs", f"unknown or incomplete material: {material!r}")
    if not support_faces:
        return _fail(record, workdir, "inputs", "support_faces is empty: the part would be free to fly away")
    if not load_faces:
        return _fail(record, workdir, "inputs", "load_faces is empty")
    if len(load_force_n) != 3 or all(f == 0 for f in load_force_n):
        return _fail(record, workdir, "inputs", "load_force_n must be (fx, fy, fz) with a non-zero force")
    if not set(support_dofs) <= {1, 2, 3} or not support_dofs:
        return _fail(record, workdir, "inputs", "support_dofs must be a subset of 1, 2, 3")
    if fidelity not in FIDELITY:
        return _fail(record, workdir, "inputs", f"fidelity must be one of {list(FIDELITY)}")

    
    f = describe_faces(step)
    if not f["ok"]:
        return _fail(record, workdir, "faces", f["error"])
    known = {x["face"] for x in f["faces"]}
    bad = (set(support_faces) | set(load_faces)) - known
    if bad:
        return _fail(record, workdir, "inputs",
                     f"unknown face numbers {sorted(bad)}; this part has faces {sorted(known)}")
    record["faces"] = f["faces"]

    both = set(support_faces) & set(load_faces)
    if both:
        return _fail(record, workdir, "inputs", f"faces {sorted(both)} are listed as both support and load")

    # The radius is settled now, from the support faces, and recorded with its basis.
    if singular_radius_mm is None:
        singular_radius_mm, basis = auto_singular_radius(f["faces"], support_faces, singular_factor)
    else:
        basis = "given"
    record["inputs"].update(singular_radius_mm=singular_radius_mm, singular_radius_basis=basis,
                           max_nodes=max_nodes)
    record["metrics"]["singular_radius_mm"] = singular_radius_mm

    # --- Stage 1: mesh
    r = mesh(step, workdir / "mesh.msh", fidelity=fidelity,
             cad_volume_mm3=cad_volume_mm3, timeout_s=timeout_s, max_nodes=max_nodes)
    record["mesh"] = r
    record["cost"]["mesh_s"] = r.get("mesh_s")
    ledger.record_tool("mesh", r.get("mesh_s"), ok=r["ok"])
    if not r["ok"]:
        return _fail(record, workdir, "mesh", r.get("error") or "; ".join(r["problems"]))

    # --- Stage 2: write the CalculiX input file
    w = write_inp(workdir / "mesh.msh", workdir / "job.inp", support_faces, load_faces,
                  load_force_n, mat, support_dofs, timeout_s)
    record["inp"] = w
    if not w["ok"]:
        return _fail(record, workdir, "inp", w["error"])
    moved = w["load_moved_fraction"]
    if moved > 0.25:
        return _fail(record, workdir, "inp", f"{moved:.0%} of the load area touches the supports; "
                                             "choose load faces away from the supports")
    if moved > 0:
        record["warnings"].append(f"{moved:.1%} of the load moved off nodes shared with a support")

    # --- Stage 3: run the solver, on the GPU (gpu_solver.py). If that fails, the GPU is
    # switched off, or this launch was sent to the CPU, CalculiX solves. A large mesh sent to
    # the CPU waits for the GPU instead: its size is only known now.
    gpu = None
    if use_gpu() and device == "cpu" and large_mesh(workdir / "job.inp"):
        device = "gpu"
        record["warnings"].append(f"{node_count(workdir / 'job.inp')} nodes is too large for the CPU: "
                                  "solved on the GPU")
    if use_gpu() and device != "cpu":
        gpu = run_gpu(workdir / "job.inp", timeout_s=timeout_s, n_cpus=solver_threads)
        ledger.record_tool("solve", gpu["solve_s"], cores=solver_threads, ok=gpu["ok"], gpu=True)
        record["cost"]["gpu_wait_s"] = gpu["wait_s"]
        if not gpu["ok"]:
            record["cost"]["gpu_failed_s"] = gpu["solve_s"]
            if llm_control():                      # the LLM decides what to do about it
                record["solver"], record["solver_status"] = "torch-fem GPU", "failed"
                return _fail(record, workdir, "solve", f"GPU solve failed: {gpu['error']}")
            record["warnings"].append(f"GPU solve failed, solved with CalculiX instead: {gpu['error']}")
            gpu = None
    if gpu:
        s = gpu
    else:
        s = run_ccx(workdir / "job.inp", timeout_s=timeout_s, n_cpus=solver_threads)
        ledger.record_tool("solve", s.get("solve_s"), cores=solver_threads, ok=s["ok"])
    record["solver"] = "torch-fem GPU" if gpu else "CalculiX"
    record["cost"]["solve_s"] = s.get("solve_s")
    if not s["ok"]:
        record["solver_status"] = "failed"
        return _fail(record, workdir, "solve", s["error"])
    record["solver_status"] = "finished"

    # --- Stage 4: read the results into metrics
    if gpu:
        res = gpu_metrics(s["npz_path"], w["nodes_path"], mat, cad_volume_mm3, load_force_n, singular_radius_mm)
    else:
        res = compute_metrics(s["dat_path"], s["frd_path"], w["nodes_path"], mat, cad_volume_mm3,
                              load_force_n, singular_radius_mm)
    if not res["ok"]:
        return _fail(record, workdir, "results", res["error"])
    record["metrics"].update(res["metrics"])      # fills in the empty metric slots
    record["warnings"] += res["warnings"]

    # Every stage passed, so this is a real success at last.
    record.update(status="success", stage="results")
    return _finish(record, workdir)