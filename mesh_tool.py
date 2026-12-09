# mesh_tool.py
import subprocess, sys, json, pathlib, textwrap, time
from runner import run_harness

# NEW: fidelity names -> how many elements to fit across the shortest edge.
# Edit these numbers if the counts below turn out too big or too small.
FIDELITY = {"coarse": 2, "medium": 3, "fine": 4}

# No node limit: every mesh goes to the solver, and the solve's time limits are what stop a huge one. A number
# here (or max_nodes in a value table) brings the limit back. For scale: a 1 mm ledge on a 75 mm part made
# 1.65 million nodes and the solve timed out at 300 s.
MAX_NODES = None
SHORT_EDGE_MM = 2.0          # the edge length the failure message asks the designer to stay above


def mesh(step_path, msh_path, fidelity="coarse", size_floor=0.5, timeout_s=60,
         cad_volume_mm3=None, vol_tol=0.01, sicn_floor=0.05, max_nodes=MAX_NODES):
    # CHANGED: size_max/size_min parameters are gone, replaced by fidelity
    # and size_floor (the smallest element size we ever allow, in mm).
    n_across = FIDELITY[fidelity]    # NEW: look up the number for this level

    t0 = time.time()
    r = run_harness("mesh", [step_path, msh_path, n_across, size_floor], timeout_s)
    mesh_s = round(time.time() - t0, 2)

    if not r["ok"]:
        return {"ok": False, "stage": "mesh", "error": r["error"], "mesh_s": mesh_s}

    info = r["data"]

    problems = []
    if max_nodes and info["n_nodes"] > max_nodes:
        at = info.get("shortest_edge_at_mm")
        where = f" near x={at[0]:g}, y={at[1]:g}, z={at[2]:g}" if at else ""
        problems.append(
            f"mesh too fine to solve: {info['n_nodes']:,} nodes, limit {max_nodes:,}. The shortest edge "
            f"in the part is {info['shortest_edge_mm']:.2f} mm{where}, which forces "
            f"{info['size_max_mm']:.2f} mm elements everywhere. Keep every edge at least "
            f"{SHORT_EDGE_MM:g} mm long: avoid ledges, steps, overhangs and slivers narrower than that")
    if info["element_types"] != [11]:
        problems.append(f"expected only 10-node tets (type 11), got {info['element_types']}")
    if info["n_tets"] == 0:
        problems.append("mesh has no tetrahedra")

    if info["n_inverted"] > 0:
        problems.append(f"{info['n_inverted']} inverted elements")
    elif info["sicn_min"] < sicn_floor:
        problems.append(f"worst element quality {info['sicn_min']:.3f} < {sicn_floor}")

    if cad_volume_mm3 is not None:
        vol_err = abs(info["mesh_volume_mm3"] - cad_volume_mm3) / cad_volume_mm3
        info["volume_err"] = round(vol_err, 4)
        if vol_err > vol_tol:
            problems.append(f"mesh volume differs from CAD by {vol_err:.1%}")

    return {"ok": not problems, "stage": "mesh", "problems": problems,
            "mesh_s": mesh_s, "fidelity": fidelity, **info}