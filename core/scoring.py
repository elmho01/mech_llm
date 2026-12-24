"""Checks designs against the request's limits, and ranks them.

    check(metrics, limits)             one design: is each limit met, and by how much is it missed
    rank(rows, limits, priorities)     every solved design, best first

limits is {"max_disp_mm": 0.5, "max_mass_g": 150, "min_safety_factor": 2}. metrics uses the names of schemas.Metrics.
A feasible design meets every limit. Its score is the weighted margin to the mass and deflection limits:

    score = sum of  weight * (1 - value / limit)        higher is better, 0 is on the limits
"""
import math

import pandas as pd

# name in reports, kind, key in `limits`, key in `metrics`
LIMITS = (("displacement", "max", "max_disp_mm", "max_disp_mm"),
          ("mass", "max", "max_mass_g", "mass_g"),
          ("safety_factor", "min", "min_safety_factor", "safety_factor"))
LIMIT_KEYS = tuple(key for _, _, key, _ in LIMITS)
TOL = 1e-9          # a smaller violation is rounding noise at the limit


def _number(x):
    """x as a float, or None when it is missing, NaN or infinite."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def check(metrics, limits, fidelity=None):
    """One design against every limit. excess is in the metric's units, violation is a fraction of the limit."""
    rows = []
    for name, kind, limit_key, metric_key in LIMITS:
        limit, value = limits[limit_key], _number(metrics.get(metric_key))
        excess = violation = None
        if value is not None:
            excess = max(0.0, value - limit if kind == "max" else limit - value)
            violation = excess / limit
            if violation <= TOL:
                excess = violation = 0.0
        rows.append({"metric": name, "kind": kind, "limit": limit, "value": value, "excess": excess,
                     "violation": violation, "ok": violation == 0})
    return {"feasible": all(r["ok"] for r in rows), "total_violation": sum(r["violation"] or 0.0 for r in rows),
            "limits": rows, "fidelity": fidelity}


def rank(rows, limits, priorities):
    """The solved designs of `rows` that were not discarded, best first: feasible ones by score, then the others by
    how far they miss. A design without all three numbers is left out.

    rows: dicts with design_id, status, metrics and (optional) discarded. priorities: {"mass": w, "stiffness": w}.
    Returns dicts with design_id, displacement, mass, safety_factor, violation, feasible, score, rank."""
    table = []
    for row in rows:
        if row.get("status") != "success" or row.get("discarded"):
            continue
        report = check(row.get("metrics") or {}, limits)
        values = {c["metric"]: c["value"] for c in report["limits"]}
        if None in values.values():
            continue
        table.append({"design_id": row["design_id"], **values, "violation": report["total_violation"],
                      "feasible": report["feasible"]})
    if not table:
        return []

    w_mass, w_disp = priorities.get("mass", 0), priorities.get("stiffness", 0)
    if w_mass + w_disp == 0:
        w_mass = w_disp = 1

    df = pd.DataFrame(table)
    mass_margin = 1 - df["mass"] / limits["max_mass_g"]
    disp_margin = 1 - df["displacement"] / limits["max_disp_mm"]
    score = (w_mass * mass_margin + w_disp * disp_margin) / (w_mass + w_disp)
    df["score"] = score.where(df["feasible"])                   # empty for a design that misses a limit
    df = df.sort_values(["violation", "score", "design_id"], ascending=[True, False, True])
    df["rank"] = range(1, len(df) + 1)

    ranked = df.to_dict("records")
    for d in ranked:
        if not d["feasible"]:
            d["score"] = None                                   # not NaN: these rows are sent as JSON
    return ranked
