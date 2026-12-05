"""Mesh-convergence check: solve one part at rising fidelity and compare the last two levels."""
import pathlib

from sim_job import run_simulation


def still_climbing(sizes, stresses, min_change=0.02, min_order=0.5):
    """True if stress keeps rising without settling over the last three meshes.

    As elements shrink, a converging stress takes ever smaller steps. At a singularity
    the steps barely shrink. The last step is compared with the one before it: it has to
    be smaller by at least as much as a solution converging like size**min_order would be.
    Rises below min_change are treated as mesh noise.
    """
    (h1, h2, h3), (s1, s2, s3) = sizes[-3:], stresses[-3:]
    first, last = s2 - s1, s3 - s2
    if not (h1 > h2 > h3 and first > 0 and last / s3 > min_change):
        return False
    needed = (h1 ** min_order - h2 ** min_order) / (h2 ** min_order - h3 ** min_order)
    return first / last < needed


def check_convergence(step_path, cad_volume_mm3, support_faces, load_faces, load_force_n,
                      material="steel_generic", levels=("coarse", "medium", "fine"),
                      disp_tol=0.02, stress_tol=0.07, min_growth=1.2, workdir=None, **sim_args):
    """Returns {"ok", "verdict", "disp_change", "stress_change", "rows", "records"}.

    verdict:
      converged             displacement and design stress both changed less than their tolerance
      stress_not_converged  displacement settled but stress did not: it changed too much, or it
                            keeps climbing across three meshes (often a sharp inside corner)
      not_converged         displacement is still moving; do not trust either number
      inconclusive          the finer level did not add enough elements to be a test
    """
    step = pathlib.Path(step_path)
    base = pathlib.Path(workdir) if workdir else step.parent / f"{step.stem}_conv"
    rows, records = [], []
    for level in levels:
        r = run_simulation(step, cad_volume_mm3, support_faces, load_faces, load_force_n,
                           material, fidelity=level, workdir=base / level, **sim_args)
        records.append(r)
        if r["status"] != "success":
            return {"ok": False, "error": f"{level}: {r['stage']}: {r['error']}",
                    "rows": rows, "records": records}
        m = r["metrics"]
        rows.append({"fidelity": level, "n_tets": r["mesh"]["n_tets"],
                     "size_mm": r["mesh"]["size_max_mm"],
                     "max_disp_mm": m["max_disp_mm"], "design_stress_mpa": m["design_stress_mpa"],
                     "peak_stress_mpa": m["peak_stress_mpa"], "safety_factor": m["safety_factor"]})
    a, b = rows[-2], rows[-1]
    change = lambda key: abs(b[key] - a[key]) / abs(b[key])
    disp, stress = change("max_disp_mm"), change("design_stress_mpa")
    climbing = len(rows) >= 3 and still_climbing([r["size_mm"] for r in rows],
                                                 [r["design_stress_mpa"] for r in rows])
    if b["n_tets"] < min_growth * a["n_tets"]:
        verdict = "inconclusive"
    elif disp > disp_tol:
        verdict = "not_converged"
    elif stress > stress_tol or climbing:
        verdict = "stress_not_converged"
    else:
        verdict = "converged"
    return {"ok": True, "verdict": verdict, "disp_change": disp, "stress_change": stress,
            "rows": rows, "records": records}
