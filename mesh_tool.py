# mesh_tool.py
import subprocess, sys, json, pathlib, textwrap, time
from runner import run_harness

# NEW: fidelity names -> how many elements to fit across the shortest edge.
# Edit these numbers if the counts below turn out too big or too small.
FIDELITY = {"coarse": 2, "medium": 3, "fine": 4}


def mesh(step_path, msh_path, fidelity="coarse", size_floor=0.5, timeout_s=60,
         cad_volume_mm3=None, vol_tol=0.01, sicn_floor=0.05):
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