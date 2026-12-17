"""One simulation of one part: mesh, input deck, solve (torch-fem, on the GPU or the CPU), metrics.

run_simulation() never raises for a bad input or a failed stage: it returns a record with status "failed", the
stage that failed and the reason, so the agent that made the inputs can read what was wrong."""
import contextvars
import json
import pathlib
import re
import sys

from core import meter
from core import runlog
from stages.tools import describe_faces
from stages.gpu_solver import large_mesh, llm_control, node_count, run_cpu, run_gpu, solve_metrics, use_gpu
from stages.tools import write_inp
from core import checks
from stages.mesh_tool import FIDELITY, MAX_NODES, mesh

# set by a campaign (exec_campaign) so that the event log says which device a solve really runs on
ON_DEVICE = contextvars.ContextVar("on_device", default=None)

# Material properties in mm / N / MPa units. These are typical handbook values,
# not a certificate for your stock, so confirm them before trusting a stress result.
#   E_mpa          stiffness (Young's modulus)
#   nu             Poisson's ratio
#   density_t_mm3  density in tonnes per mm^3 (steel 7850 kg/m^3 = 7.85e-9)
#   yield_mpa      stress at which the material starts to deform permanently
MATERIALS = {
    "steel_generic": {"E_mpa": 210000.0, "nu": 0.30,
                      "density_t_mm3": 7.85e-9, "yield_mpa": 250.0},
    "aluminum_6061": {"E_mpa": 68900.0, "nu": 0.33,
                      "density_t_mm3": 2.70e-9, "yield_mpa": 276.0},
    # annealed
    "stainless_304": {"E_mpa": 193000.0, "nu": 0.29,
                      "density_t_mm3": 8.00e-9, "yield_mpa": 207.0},
    # grade 5, annealed
    "titanium_6al4v": {"E_mpa": 110000.0, "nu": 0.31,
                       "density_t_mm3": 4.43e-9, "yield_mpa": 827.0},
    # C11000, half hard (annealed copper yields at about a quarter of this)
    "copper_c11000": {"E_mpa": 120000.0, "nu": 0.34,
                      "density_t_mm3": 8.90e-9, "yield_mpa": 260.0},
    # C36000 free-cutting brass, half hard (the yield is on the low side of datasheets)
    "brass_c36000": {"E_mpa": 100000.0, "nu": 0.31,
                     "density_t_mm3": 8.50e-9, "yield_mpa": 140.0},
    # Woods: USDA Wood Handbook clear wood at 12% moisture. E and yield are ALONG THE GRAIN (yield is the
    # compression strength; wood has no true yield point). Density is specific gravity x 1.12. The analysis
    # treats every material as the same in all directions, and wood is far weaker and softer across the grain,
    # so a wood result is optimistic wherever the load crosses the grain.
    "wood_oak": {"E_mpa": 12300.0, "nu": 0.37,             # white oak
                 "density_t_mm3": 0.76e-9, "yield_mpa": 51.3},
    "wood_maple": {"E_mpa": 12600.0, "nu": 0.42,           # sugar (hard) maple
                   "density_t_mm3": 0.71e-9, "yield_mpa": 54.0},
    "wood_douglas_fir": {"E_mpa": 13400.0, "nu": 0.29,     # coast
                         "density_t_mm3": 0.54e-9, "yield_mpa": 49.9},
    "wood_pine": {"E_mpa": 8500.0, "nu": 0.33,             # eastern white pine (nu: typical softwood)
                  "density_t_mm3": 0.39e-9, "yield_mpa": 33.1},
}
REQUIRED_MATERIAL_KEYS = {"E_mpa", "nu", "density_t_mm3", "yield_mpa"}

# Materials that are not in the list above: proposed by a cloud model (mixed and llm mode) and approved by the user.
# Approved ones are saved in CUSTOM_PATH and loaded from there afterwards; edit or delete that file freely.
CUSTOM_PATH = pathlib.Path(__file__).parent.parent / "settings" / "custom_materials.json"
BUILT_IN = frozenset(MATERIALS)
# wide sanity ranges that catch a wrong unit, not a wrong value
MATERIAL_RANGES = {"E_mpa": (1.0, 1.3e6), "nu": (0.0, 0.49), "density_t_mm3": (1e-11, 2.5e-8),
                   "yield_mpa": (0.1, 1.0e4)}


def check_material(name, props):
    """(name, properties) of a material that is not built in. Raises ValueError."""
    name = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,39}", name):
        raise ValueError(f"material name {name!r}: use 2 to 40 letters, digits or underscores")
    if name in BUILT_IN:
        raise ValueError(f"{name} is a built-in material")
    clean = {}
    for key, (low, high) in MATERIAL_RANGES.items():
        try:
            value = float(props[key])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"material {name}: {key} is missing or not a number") from None
        if not low <= value <= high:
            raise ValueError(f"material {name}: {key}={value:g} is outside {low:g} to {high:g}")
        clean[key] = value
    return name, clean


def add_material(name, props):
    """Make a material usable in this process. Returns its name."""
    name, clean = check_material(name, props)
    MATERIALS[name] = clean
    return name


def describe_material(name):
    m = MATERIALS[name]
    return (f"E {m['E_mpa'] / 1000:g} GPa, Poisson {m['nu']:g}, density {m['density_t_mm3'] * 1e12:g} kg/m3, "
            f"yield {m['yield_mpa']:g} MPa")


def saved_materials():
    """What CUSTOM_PATH holds."""
    try:
        data = json.loads(CUSTOM_PATH.read_text())
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        print(f"{CUSTOM_PATH.name} could not be read and is ignored: {e}", file=sys.stderr)
        return {}


def save_material(name):
    """Keep an approved material for later runs. Built-in materials are not written."""
    if name in BUILT_IN:
        return
    data = saved_materials()
    data[name] = MATERIALS[name]
    CUSTOM_PATH.write_text(json.dumps(data, indent=2))


for _name, _props in saved_materials().items():
    try:
        add_material(_name, _props)
    except ValueError as e:
        print(f"{CUSTOM_PATH.name}: {e}", file=sys.stderr)

# Stress next to a held face is not used for the safety factor (it is a singularity). The
# distance ignored is, unless given, SINGULAR_FACTOR times the radius of the largest support
# hole, and SINGULAR_DEFAULT_MM when no support face is a hole. The factor is a starting value
# that has not been checked against the reference parts.
_CHECKS = checks.load("simulation")
SINGULAR_FACTOR = _CHECKS["singular_factor"]
SINGULAR_DEFAULT_MM = _CHECKS["singular_default_mm"]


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
    runlog.write("simulation", workdir=str(workdir), sim_stage=record.get("stage"), **{k: record.get(k) for k in (
        "status", "error", "inputs", "mesh", "solver", "solver_status", "metrics", "warnings")})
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


def _announce(text):
    say = ON_DEVICE.get()
    if say:
        say(text)


def _try_gpu(record, inp, timeout_s, solver_threads, wait):
    """Solve on the GPU. Returns the result, or None when the CPU should solve instead: the card is busy
    (wait=False), or the solve failed."""
    gpu = run_gpu(inp, timeout_s=timeout_s, n_cpus=solver_threads, wait=wait,
                  on_solve=lambda: _announce("on the GPU"))
    if gpu.get("busy"):
        record["warnings"].append("the GPU was busy: solved on the CPU")
        return None
    meter.book_row({"gpu_s": gpu["gpu_s"]})
    record["cost"]["gpu_wait_s"] = gpu["wait_s"]
    if gpu["ok"]:
        return gpu
    record["cost"]["gpu_failed_s"] = gpu["solve_s"]
    if llm_control():                      # the LLM decides what to do about it
        record["solver"], record["solver_status"] = "torch-fem GPU", "failed"
        raise _Failed("solve", f"GPU solve failed: {gpu['error']}")
    record["warnings"].append(f"GPU solve failed, solved on the CPU instead: {gpu['error']}")
    return None


def _solve_stage(record, workdir, device, timeout_s, solver_threads):
    """Run the solver: on the GPU (gpu_solver.py), or on the CPU when this launch was sent there, the GPU is
    busy, switched off or failed. A mesh too large for the CPU waits for the GPU instead: its size is only known
    now. Returns (solver result, True when the GPU solved)."""
    inp = workdir / "job.inp"
    large = large_mesh(inp)
    if use_gpu() and device == "cpu" and large:
        device = "gpu"
        record["warnings"].append(f"{node_count(inp)} nodes is too large for the CPU: solved on the GPU")
    gpu = _try_gpu(record, inp, timeout_s, solver_threads, large) if use_gpu() and device != "cpu" else None
    if gpu:
        s = gpu
    else:
        _announce(f"on the CPU, {solver_threads} thread(s)")
        s = run_cpu(inp, timeout_s=timeout_s, n_cpus=solver_threads)
    record["solver"] = "torch-fem GPU" if gpu else "torch-fem CPU"
    record["cost"]["solve_s"] = s.get("solve_s")
    if not s["ok"]:
        record["solver_status"] = "failed"
        raise _Failed("solve", s["error"])
    record["solver_status"] = "finished"
    return s, bool(gpu)


def _metrics_stage(record, s, w, mat, cad_volume_mm3, load_force_n, singular_radius_mm):
    """Read the solver's output into the record's metrics."""
    res = solve_metrics(s["npz_path"], w["nodes_path"], mat, cad_volume_mm3, load_force_n, singular_radius_mm)
    if not res["ok"]:
        raise _Failed("results", res["error"])
    record["metrics"].update(res["metrics"])      # fills in the empty metric slots
    record["warnings"] += res["warnings"]


def run_simulation(
    step_path,                  # the CAD file from tools.build()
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
    solver_threads=1,           # CPU threads the solver may use (AuCaM is charged the CPU time they really used)
    device="gpu",               # "cpu": solve on the CPU and leave the GPU alone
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
        s, _ = _solve_stage(record, workdir, device, timeout_s, solver_threads)
        _metrics_stage(record, s, w, mat, cad_volume_mm3, load_force_n, singular_radius_mm)
    except _Failed as e:
        return _fail(record, workdir, e.stage, e.error)
    record.update(status="success", stage="results")      # every stage passed
    return _finish(record, workdir)
