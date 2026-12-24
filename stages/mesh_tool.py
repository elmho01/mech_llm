"""Meshes a STEP file with Gmsh (in a subprocess) and checks the mesh before it goes to a solver."""
import time

from core import checks
from core.processes import run_harness

# fidelity -> how many elements to fit across the shortest edge of the part
_CHECKS = checks.load("mesh")
FIDELITY = _CHECKS["element_order_by_fidelity"]

# fidelity -> about how many nodes the whole part may come to. The element size is never finer than the part's
# volume allows at this count (mesh_harness.py), so a big part gets bigger elements and a small one finer, and a
# tiny edge cannot force millions of nodes. Starting values, not tuned: a 637,000-node coarse desk meshed in 16 s
# and solved on the GPU; None for a fidelity switches the budget off. Not in the value table, like FIDELITY.
NODE_BUDGET = _CHECKS["node_budget"]

# No node limit: every mesh goes to the solver, and the solve's time limits are what stop a huge one. A number
# here (or max_nodes in a value table) brings the limit back. For scale: a 1 mm ledge on a 75 mm part made
# 1.65 million nodes and the solve timed out at 300 s.
MAX_NODES = None
SHORT_EDGE_MM = _CHECKS["short_edge_mm"]          # the edge length the failure message asks the designer to stay above


def _too_fine_message(info, max_nodes):
    at = info.get("shortest_edge_at_mm")
    where = f" near x={at[0]:g}, y={at[1]:g}, z={at[2]:g}" if at else ""
    return (f"mesh too fine to solve: {info['n_nodes']:,} nodes, limit {max_nodes:,}. The shortest edge "
            f"in the part is {info['shortest_edge_mm']:.2f} mm{where}, which forces "
            f"{info['size_max_mm']:.2f} mm elements everywhere. Keep every edge at least "
            f"{SHORT_EDGE_MM:g} mm long: avoid ledges, steps, overhangs and slivers narrower than that")


def _mesh_problems(info, max_nodes, sicn_floor):
    """What is wrong with the mesh itself: size, element type, empty, inverted or poor elements."""
    problems = []
    if max_nodes and info["n_nodes"] > max_nodes:
        problems.append(_too_fine_message(info, max_nodes))
    if info["element_types"] != [11]:
        problems.append(f"expected only 10-node tets (type 11), got {info['element_types']}")
    if info["n_tets"] == 0:
        problems.append("mesh has no tetrahedra")
    if info["n_inverted"] > 0:
        problems.append(f"{info['n_inverted']} inverted elements")
    elif info["sicn_min"] < sicn_floor:
        problems.append(f"worst element quality {info['sicn_min']:.3f} < {sicn_floor}")
    return problems


def measure(step_path, timeout_s=60):
    """{"ok", "shortest_edge_mm", "shortest_edge_at_mm", "volume_mm3", "bbox_mm"} of a part, without meshing it."""
    r = run_harness("mesh", [step_path, "--measure", 0, 0], timeout_s)
    return {"ok": True, **r["data"]} if r["ok"] else {"ok": False, "error": r["error"]}


def mesh(step_path, msh_path, fidelity="coarse", size_floor=0.5, timeout_s=60,
         cad_volume_mm3=None, vol_tol=0.01, sicn_floor=0.05, max_nodes=MAX_NODES,
         elements_across=None, node_budget=None):
    """Mesh the part. size_floor is the smallest element size ever allowed, in mm; NODE_BUDGET raises it for a part
    whose volume would otherwise need more nodes than the fidelity allows.

    With cad_volume_mm3 the mesh volume must match the CAD volume within vol_tol.

    elements_across and node_budget, when given, are used instead of the fidelity's numbers, and are then reported
    with size_floor in the result."""
    n_across = FIDELITY[fidelity] if elements_across is None else elements_across
    budget = (NODE_BUDGET.get(fidelity) or 0) if node_budget is None else node_budget
    chosen = ({} if elements_across is None and node_budget is None else
              {"elements_across": n_across, "node_budget": budget, "size_floor_mm": size_floor})
    t0 = time.time()
    r = run_harness("mesh", [step_path, msh_path, n_across, size_floor, budget], timeout_s)
    mesh_s = round(time.time() - t0, 2)
    if not r["ok"]:
        return {"ok": False, "stage": "mesh", "error": r["error"], "mesh_s": mesh_s, **chosen}

    info = r["data"]
    problems = _mesh_problems(info, max_nodes, sicn_floor)
    if cad_volume_mm3 is not None:
        vol_err = abs(info["mesh_volume_mm3"] - cad_volume_mm3) / cad_volume_mm3
        info["volume_err"] = round(vol_err, 4)
        if vol_err > vol_tol:
            problems.append(f"mesh volume differs from CAD by {vol_err:.1%}")
    return {"ok": not problems, "stage": "mesh", "problems": problems, "mesh_s": mesh_s,
            "fidelity": fidelity, **chosen, **info}
