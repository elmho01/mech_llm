"""Design's helpers: run a CAD script and check the shape it makes, and check the part's weight."""
from core import runlog
from core.materials import MATERIALS
from core.processes import run_harness


def build(script_path, step_path, timeout_s=60):
    """Run the script and check the shape: valid, exactly one solid, positive volume.

    Returns {"ok", "stage": "script" | "gate", ...}; "problems" lists what the shape check found."""
    r = run_harness("cad", [script_path, step_path], timeout_s)
    if not r["ok"]:
        return {"ok": False, "stage": "script", "error": r["error"]}
    info = r["data"]
    problems = []
    if not info["valid"]:
        problems.append("shape failed isValid()")
    if info["n_solids"] != 1:
        problems.append(f"expected 1 solid, got {info['n_solids']}")
    if info["volume_mm3"] <= 0:
        problems.append("non-positive volume")
    return {"ok": not problems, "stage": "gate", "problems": problems, **info}


def too_heavy(job, rec):
    """(mass in g, error text) when a valid design weighs more than the limit, else None. The mass is known from the
    volume, so such a part is not set up or simulated."""
    material = MATERIALS[job.requirements.material]
    volume = (rec.get("result") or {}).get("volume_mm3")
    if not volume:
        return None
    mass = volume * material["density_t_mm3"] * 1e6          # tonnes to grams
    limit = job.requirements.max_mass_g
    runlog.write("mass_check", mass_g=round(mass, 1), limit_g=limit, ok=mass <= limit)
    if mass <= limit:
        return None
    return mass, (f"The design weighs {mass:.0f} g ({volume / 1000:.0f} cm3 of {job.requirements.material}) and "
                  f"the mass limit is {limit:g} g, so it cannot pass and was not simulated.")
