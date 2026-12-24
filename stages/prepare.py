"""Setup's helpers: list a part's faces, mesh it, and write the solver's input deck.

    record = prepare_deck(job, step, cad_volume_mm3, faces, choice, folder, **MESH_LEVELS["coarse"])
    record["stage"]                                # None: the deck is ready, else "mesh" or "inp": what failed
    save_prepared(setup_dir, folder, record, cad_volume_mm3)     # solve.solve_deck solves this one

Every mode meshes through prepare_deck and only the numbers differ: static, rules and mixed use a level of MESH_LEVELS
and the two limits below; in llm mode a model picks the mesh and judges it, so it passes its own.
"""
import json
import pathlib
import time

from core import runlog
from core.materials import MATERIALS
from core.processes import run_harness

# elements_across: elements that fit across the part's shortest edge. node_budget: about how many nodes the whole part
# may come to; it raises the element size of a big part, so a tiny edge cannot force millions of nodes.
# size_floor_mm: the smallest element size allowed.
MESH_LEVELS = {
    "coarse": {"elements_across": 2, "node_budget": 150_000, "size_floor_mm": 0.5},
    "medium": {"elements_across": 3, "node_budget": 800_000, "size_floor_mm": 0.5},
    "fine": {"elements_across": 4, "node_budget": 1_600_000, "size_floor_mm": 0.5},
}
MIN_QUALITY = 0.05              # worst element quality (SICN, 1 is perfect) a mesh may have
MAX_LOAD_MOVED = 0.25           # share of the load area that may touch the supports
VOLUME_TOL = 0.01               # the mesh volume must match the CAD volume within this
SHORT_EDGE_MM = 2.0             # the edge length the too-fine message asks the designer to stay above
# Stress next to a held face grows without limit as the mesh is refined, so it is left out of the safety factor within
# this distance: a multiple of the largest support hole's radius, or a fixed distance when no support is a hole.
STRESS_RADIUS_FACTOR = 1.5
STRESS_RADIUS_FLAT_MM = 3.0
LOAD_PATCH_RADIUS_MM = 5.0      # a load at one position acts on the flat load faces only this close to it

PREPARED = "prepared.json"      # in the setup folder: which deck to solve


# ---------------- faces ----------------
def describe_faces(step_path, timeout_s=60):
    r = run_harness("faces", [step_path], timeout_s)
    return {"ok": True, "faces": r["data"]} if r["ok"] else {"ok": False, "error": r["error"]}


def hole_diameter_mm(face):
    """Diameter of a cylinder face from its bounding box: the mean of the two extents closest
    in size. A face that is only part of a bore can give too small a value."""
    e = sorted(face["extent_mm"])
    a, b = min(((e[0], e[1]), (e[1], e[2])), key=lambda p: p[1] - p[0])
    return (a + b) / 2


def support_hole_radius(faces, support_faces):
    """The largest support hole's radius in mm, or None when no support face is a hole."""
    d = [hole_diameter_mm(f) for f in faces if f["face"] in set(support_faces) and f["type"] == "Cylinder"]
    return max(d) / 2 if d else None


# ---------------- mesh ----------------
def measure(step_path, timeout_s=60):
    """{"ok", "shortest_edge_mm", "shortest_edge_at_mm", "volume_mm3", "bbox_mm"} of a part, without meshing it."""
    r = run_harness("mesh", [step_path, "--measure"], timeout_s)
    return {"ok": True, **r["data"]} if r["ok"] else {"ok": False, "error": r["error"]}


def _too_fine_message(info, max_nodes):
    x, y, z = info["shortest_edge_at_mm"]
    return (f"mesh too fine to solve: {info['n_nodes']:,} nodes, limit {max_nodes:,}. The shortest edge "
            f"in the part is {info['shortest_edge_mm']:.2f} mm near x={x:g}, y={y:g}, z={z:g}, which forces "
            f"{info['size_max_mm']:.2f} mm elements everywhere. Keep every edge at least "
            f"{SHORT_EDGE_MM:g} mm long: avoid ledges, steps, overhangs and slivers narrower than that")


def mesh(step_path, msh_path, cad_volume_mm3, *, elements_across, node_budget, size_floor_mm, min_quality, max_nodes,
         timeout_s):
    """Mesh the part and check the mesh. Returns {"ok", "problems" or "error", the settings, the mesh's numbers}."""
    used = {"elements_across": elements_across, "node_budget": node_budget, "size_floor_mm": size_floor_mm}
    t0 = time.time()
    r = run_harness("mesh", [step_path, msh_path, elements_across, size_floor_mm, node_budget], timeout_s)
    mesh_s = round(time.time() - t0, 2)
    if not r["ok"]:
        return {"ok": False, "error": r["error"], "mesh_s": mesh_s, **used}

    info = r["data"]
    problems = []
    if max_nodes and info["n_nodes"] > max_nodes:
        problems.append(_too_fine_message(info, max_nodes))
    if info["element_types"] != [11]:
        problems.append(f"expected only 10-node tets (type 11), got {info['element_types']}")
    if info["n_inverted"] > 0:
        problems.append(f"{info['n_inverted']} inverted elements")
    elif info["sicn_min"] < min_quality:
        problems.append(f"worst element quality {info['sicn_min']:.3f} < {min_quality}")
    volume_err = abs(info["mesh_volume_mm3"] - cad_volume_mm3) / cad_volume_mm3
    if volume_err > VOLUME_TOL:
        problems.append(f"mesh volume differs from CAD by {volume_err:.1%}")
    return {"ok": not problems, "problems": problems, "mesh_s": mesh_s, **used, **info,
            "volume_err": round(volume_err, 4)}


# ---------------- input deck ----------------
def write_inp(msh_path, inp_path, choice, job, load_point, timeout_s):
    """Write the input deck of a mesh. Returns {"ok", ...} with what the writer reported."""
    r = job.requirements
    spec = {"support_faces": choice["support_faces"], "load_faces": choice["load_faces"], "load_force_n": list(r.load),
            "material": MATERIALS[r.material], "support_dofs": list(job.support_dofs), "load_point": load_point,
            "load_patch_radius_mm": LOAD_PATCH_RADIUS_MM}
    spec_path = inp_path.with_suffix(".spec.json")
    spec_path.write_text(json.dumps(spec))
    out = run_harness("inp", [msh_path, inp_path, spec_path], timeout_s)
    return {"ok": True, **out["data"]} if out["ok"] else {"ok": False, "error": out["error"]}


def _patch_point(load_point, faces, load_faces):
    """The load position, if the force is to act only on the part of the load faces around it: a position was given
    and every load face is flat. A hole or other curved face carries the load over its whole surface."""
    flat = all(f["type"] == "Plane" for f in faces if f["face"] in set(load_faces))
    return list(load_point) if load_point and flat else None


# ---------------- both, in order ----------------
def prepare_deck(job, step_path, cad_volume_mm3, faces, choice, folder, *, elements_across, node_budget, size_floor_mm,
                 min_quality=MIN_QUALITY, max_load_moved=MAX_LOAD_MOVED, max_nodes=None, stress_radius_mm=None,
                 fidelity=None, timeout_s=300):
    """Mesh the part and write its input deck in `folder`.

    faces: the face table. choice: {"support_faces", "load_faces"}. min_quality 0 and max_load_moved None: nothing is
    rejected for them, because the caller judges. stress_radius_mm None: from the support holes. fidelity: the name of
    the mesh level, for the record only.

    Returns the simulation record so far. Its stage is None when the deck is ready, else "mesh" or "inp" with the
    error; solve_deck fills in the rest."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if stress_radius_mm is None:
        hole = support_hole_radius(faces, choice["support_faces"])
        stress_radius_mm, basis = ((STRESS_RADIUS_FLAT_MM, "default") if hole is None else
                                   (round(STRESS_RADIUS_FACTOR * hole, 3), "hole"))
    else:
        basis = "given"
    r = job.requirements
    record = {"status": "failed", "stage": None, "error": None,
              "inputs": {"step_path": str(step_path), "support_faces": list(choice["support_faces"]),
                         "load_faces": list(choice["load_faces"]), "load_force_n": list(r.load),
                         "load_point": list(r.load_point or []), "support_dofs": list(job.support_dofs),
                         "material": r.material, "fidelity": fidelity, "singular_radius_mm": stress_radius_mm,
                         "singular_radius_basis": basis, "max_nodes": max_nodes},
              "faces": faces, "mesh": None, "inp": None, "solver_status": "not_run",
              "metrics": {"singular_radius_mm": stress_radius_mm}, "warnings": [], "cost": {}}

    def failed(stage, error):
        record.update(stage=stage, error=error)
        return _logged(record, folder)

    m = mesh(step_path, folder / "mesh.msh", cad_volume_mm3, elements_across=elements_across, node_budget=node_budget,
             size_floor_mm=size_floor_mm, min_quality=min_quality, max_nodes=max_nodes, timeout_s=timeout_s)
    if fidelity:
        m["fidelity"] = fidelity
    record["mesh"], record["cost"]["mesh_s"] = m, m["mesh_s"]
    if not m["ok"]:
        return failed("mesh", m.get("error") or "; ".join(m["problems"]))

    deck = write_inp(folder / "mesh.msh", folder / "job.inp", choice, job,
                     _patch_point(r.load_point, faces, choice["load_faces"]), timeout_s)
    record["inp"] = deck
    if not deck["ok"]:
        return failed("inp", deck["error"])
    moved = deck["load_moved_fraction"]
    if max_load_moved is not None and moved > max_load_moved:
        return failed("inp", f"{moved:.0%} of the load area touches the supports; "
                             "choose load faces away from the supports")
    if moved > 0:
        record["warnings"].append(f"{moved:.1%} of the load moved off nodes shared with a support")
    return _logged(record, folder)


def _logged(record, folder):
    runlog.write("prepare_deck", folder=str(folder), failed_at=record["stage"], error=record["error"],
                 inputs=record["inputs"], mesh=record["mesh"], warnings=record["warnings"])
    return record


def save_prepared(setup_dir, folder, record, cad_volume_mm3):
    """Say which deck of setup_dir the solve takes."""
    (pathlib.Path(setup_dir) / PREPARED).write_text(json.dumps(
        {"folder": pathlib.Path(folder).name, "cad_volume_mm3": cad_volume_mm3,
         "material": MATERIALS[record["inputs"]["material"]], "record": record}, indent=2))
