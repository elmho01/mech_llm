"""Step 8 test: scoring on hand-made examples.

    python step8_test.py offline    # every check is a hand-computed value
    python step8_test.py demo       # print the ranking of the main example

scoring_config.json (next to this file) is read by one check.

No model, no CAD, no solver and no files are used. Expected values are worked out
by hand in the comments next to each check.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import scoring as S

_results: list = []


def check(name: str, cond: bool) -> None:
    _results.append((name, bool(cond)))
    if not cond:
        print(f"FAIL  {name}")


def close(a, b, tol: float = 1e-9) -> bool:
    return a is not None and b is not None and abs(a - b) <= tol


def D(design_id, mass, disp, sf, status="success", fidelity=None):
    return S.Design(design_id, status,
                    {"mass": mass, "displacement": disp, "safety_factor": sf}, fidelity)


# Limits of the main example: displacement <= 0.10 mm, mass <= 200 g, safety factor >= 1.5.
LIMITS = S.default_limits(max_displacement=0.10, max_mass=200.0, min_safety_factor=1.5)

D1 = D("D1", 150, 0.08, 2.0)    # feasible
D2 = D("D2", 180, 0.05, 1.8)    # feasible
D3 = D("D3", 220, 0.09, 1.6)    # mass over by 20 g
D4 = D("D4", 190, 0.12, 1.2)    # displacement and safety factor both missed
D5 = D("D5", 250, 0.15, 1.0)    # all three missed
D6 = S.Design("D6", "failed", {})   # failed record, no metrics
D7 = D("D7", 160, 0.09, 1.9)    # feasible, dominated by D1
ALL = [D1, D2, D3, D4, D5, D6, D7]


def violations() -> None:
    r1 = S.check_limits(D1, LIMITS)
    check("D1 feasible, total violation 0", r1.feasible and r1.total_violation == 0.0)

    # D3: mass (220-200)/200 = 0.10; displacement and safety factor met.
    r3 = S.check_limits(D3, LIMITS)
    by = {c.metric: c for c in r3.checks}
    check("D3 not feasible", not r3.feasible)
    check("D3 mass excess is 20 g", close(by["mass"].excess, 20.0))
    check("D3 mass violation 0.10", close(by["mass"].violation, 0.10))
    check("D3 displacement and safety factor met", by["displacement"].ok and by["safety_factor"].ok)
    check("D3 total violation 0.10", close(r3.total_violation, 0.10))

    # D4: displacement (0.12-0.10)/0.10 = 0.2; safety factor (1.5-1.2)/1.5 = 0.2; mass met. Total 0.4.
    r4 = S.check_limits(D4, LIMITS)
    by = {c.metric: c for c in r4.checks}
    check("D4 displacement violation 0.2", close(by["displacement"].violation, 0.2))
    check("D4 safety factor violation 0.2 (a min limit)", close(by["safety_factor"].violation, 0.2))
    check("D4 mass met", by["mass"].ok and by["mass"].violation == 0.0)
    check("D4 total violation 0.4", close(r4.total_violation, 0.4))

    # D5: mass 50/200 = 0.25; displacement 0.05/0.10 = 0.5; safety factor 0.5/1.5 = 1/3. Total 13/12 = 1.0833...
    r5 = S.check_limits(D5, LIMITS)
    check("D5 total violation 13/12", close(r5.total_violation, 0.25 + 0.5 + 1 / 3))

    # A value exactly at a limit is met.
    r_edge = S.check_limits(D("E", 200.0, 0.10, 1.5), LIMITS)
    check("values exactly at the limits are feasible", r_edge.feasible and r_edge.total_violation == 0.0)

    # Failed record and missing metric are unscored.
    r6 = S.check_limits(D6, LIMITS)
    check("failed record is not scored and not feasible", (not r6.scored) and (not r6.feasible))
    r_miss = S.check_limits(D("M", 150, 0.08, None), LIMITS)
    sf = [c for c in r_miss.checks if c.metric == "safety_factor"][0]
    check("missing metric: value, violation None and ok False", sf.value is None and sf.violation is None and not sf.ok)
    check("missing metric makes the design unscored", not r_miss.scored)

    # A limit of exactly 0 uses the excess itself: displacement 0.05 over a 0 limit -> 0.05.
    r_zero = S.check_limits(D("Z", 150, 0.05, 2.0), [S.Limit("displacement", "max", 0.0)])
    check("limit of 0 uses the absolute excess", close(r_zero.total_violation, 0.05))


def fronts_and_ranking() -> None:
    d1 = S.score_designs([D1], S.default_objectives(), LIMITS).get("D1")
    d7 = S.score_designs([D7], S.default_objectives(), LIMITS).get("D7")
    check("a single feasible design is front 0", d1.front == 0 and d7.front == 0)

    rk = S.score_designs(ALL, S.default_objectives(), LIMITS)
    # D1 (150, 0.08, 2.0) and D2 (180, 0.05, 1.8) trade off. D7 (160, 0.09, 1.9) is worse than D1 everywhere.
    # D3, D4, D5 are infeasible with violations 0.10 < 0.4 < 13/12, so each is its own front, behind every feasible design.
    check("fronts", rk.fronts == [["D1", "D2"], ["D7"], ["D3"], ["D4"], ["D5"]])
    check("failed design has no front or rank", rk.get("D6").front is None and rk.get("D6").rank is None)
    check("ranking order, failed last", rk.ids() == ["D1", "D2", "D7", "D3", "D4", "D5", "D6"])
    check("ranks 1 to 6 then None", [e.rank for e in rk.entries] == [1, 2, 3, 4, 5, 6, None])

    # Constrained dominance spelled out.
    s = {e.design_id: e for e in rk.entries}
    check("feasible D7 dominates infeasible D3", S.constrained_dominates(s["D7"], s["D3"]))
    check("infeasible D3 does not dominate feasible D7", not S.constrained_dominates(s["D3"], s["D7"]))
    check("lower violation wins although mass is worse (D3 over D4)", S.constrained_dominates(s["D3"], s["D4"]))
    check("D1 and D2 do not dominate each other", not S.constrained_dominates(s["D1"], s["D2"]) and not S.constrained_dominates(s["D2"], s["D1"]))
    check("D1 dominates D7", S.constrained_dominates(s["D1"], s["D7"]))

    # Equal violations share a front.
    twin_a = D("A", 210, 0.05, 2.0)   # mass 0.05
    twin_b = D("B", 210, 0.06, 1.9)   # mass 0.05
    rt = S.score_designs([twin_a, twin_b], S.default_objectives(), LIMITS)
    check("equal violations are in the same front", rt.fronts == [["A", "B"]])

    # Nothing feasible: ranked by violation; no Tchebycheff reference.
    rn = S.score_designs([D5, D4, D3], S.default_objectives(), LIMITS)
    check("no feasible design: ordered by violation", rn.ids() == ["D3", "D4", "D5"])
    check("no feasible design: no ideal, nadir or Tchebycheff score", rn.ideal is None and rn.nadir is None and rn.get("D3").tchebycheff is None)


def tcheb() -> None:
    # Feasible set D1, D2, D7. In "smaller is better" form the third objective is -safety factor.
    # ideal: mass 150, displacement 0.05, safety factor 2.0.  nadir: mass 180, displacement 0.09, safety factor 1.8.
    # Normalized (value - ideal) / (nadir - ideal):
    #   D1: mass 0,      displacement 0.75, safety 0
    #   D2: mass 1,      displacement 0,    safety 1
    #   D7: mass 1/3,    displacement 1,    safety 0.5
    # Equal weights 1/3: max term D1 0.25, D2 1/3, D7 1/3.
    rk = S.score_designs(ALL, S.default_objectives(), LIMITS)
    check("ideal point", rk.ideal == {"mass": 150, "displacement": 0.05, "safety_factor": 2.0})
    check("nadir point", close(rk.nadir["mass"], 180) and close(rk.nadir["displacement"], 0.09) and close(rk.nadir["safety_factor"], 1.8))
    check("Tchebycheff D1 = 0.25", close(rk.get("D1").tchebycheff, 0.25))
    check("Tchebycheff D2 = 1/3", close(rk.get("D2").tchebycheff, 1 / 3))
    check("Tchebycheff D7 = 1/3", close(rk.get("D7").tchebycheff, 1 / 3))
    check("infeasible designs have no Tchebycheff score", rk.get("D3").tchebycheff is None and rk.get("D6").tchebycheff is None)

    # Weights are normalized: (1, 1, 1) gives the same scores as 1/3 each.
    rk_u = S.score_designs(ALL, S.default_objectives(3.0, 3.0, 3.0), LIMITS)
    check("weights (3, 3, 3) give the same score as equal weights", close(rk_u.get("D1").tchebycheff, 0.25))

    # Weights 0.1, 0.8, 0.1 (mass, displacement, safety):
    #   D1: max(0, 0.8*0.75, 0) = 0.6   D2: max(0.1*1, 0, 0.1*1) = 0.1   D7: max(0.1/3, 0.8*1, 0.1*0.5) = 0.8
    rk_w = S.score_designs(ALL, S.default_objectives(0.1, 0.8, 0.1), LIMITS)
    check("Tchebycheff D1 = 0.6 with displacement weighted", close(rk_w.get("D1").tchebycheff, 0.6))
    check("Tchebycheff D2 = 0.1 with displacement weighted", close(rk_w.get("D2").tchebycheff, 0.1))
    check("Tchebycheff D7 = 0.8 with displacement weighted", close(rk_w.get("D7").tchebycheff, 0.8))
    # Same front, so the weights decide the order inside it; D7 stays behind in front 1.
    check("weights reorder inside front 0", rk_w.ids()[:3] == ["D2", "D1", "D7"])
    check("fronts do not depend on the weights", rk_w.fronts == rk.fronts)

    # Parent selection: Tchebycheff among the feasible, then infeasible by violation (D3 0.10 first).
    check("parents, k=4, fills with the least violating", S.select_parents(rk_w, 4) == ["D2", "D1", "D7", "D3"])
    check("parents, feasible only", S.select_parents(rk_w, 5, feasible_only=True) == ["D2", "D1", "D7"])
    check("parents, k=2", S.select_parents(rk_w, 2) == ["D2", "D1"])
    check("parents with nothing feasible come from the infeasible",
          S.select_parents(S.score_designs([D5, D4], S.default_objectives(), LIMITS), 1) == ["D4"])

    # One feasible design: no spread, score 0.
    r_one = S.score_designs([D1, D5], S.default_objectives(), LIMITS)
    check("single feasible design scores 0", close(r_one.get("D1").tchebycheff, 0.0))

    # Given bounds replace the feasible-set values for that metric: ideal mass 100, nadir mass 200.
    # With only mass weighted, D1 = (150-100)/(200-100) = 0.5.
    rk_b = S.score_designs(ALL, S.default_objectives(1.0, 0.0, 0.0), LIMITS, bounds={"mass": (100, 200)})
    check("bounds replace the feasible ideal and nadir for that metric", close(rk_b.get("D1").tchebycheff, 0.5))
    check("bounds shown as ideal and nadir", rk_b.ideal["mass"] == 100 and rk_b.nadir["mass"] == 200)


def hv() -> None:
    check("hypervolume of nothing is 0", S.hypervolume([], (4, 4)) == 0.0)
    check("1D: a point at 1 with reference 4 gives 3", close(S.hypervolume([(1,)], (4,)), 3.0))
    # 2D staircase (1,3), (2,2), (3,1), reference (4,4): 3*1 + 2*1 + 1*1 = 6.
    check("2D staircase = 6", close(S.hypervolume([(1, 3), (2, 2), (3, 1)], (4, 4)), 6.0))
    check("2D: a dominated point adds nothing", close(S.hypervolume([(1, 3), (2, 2), (3, 1), (3, 3)], (4, 4)), 6.0))
    check("2D: a point on the reference edge adds nothing", close(S.hypervolume([(1, 3), (2, 2), (3, 1), (4, 0)], (4, 4)), 6.0))
    check("2D: a point beyond the reference adds nothing", close(S.hypervolume([(1, 3), (5, 0)], (4, 4)), 3.0))
    check("one 3D point (1,1,1) with reference (2,2,2) gives 1", close(S.hypervolume([(1, 1, 1)], (2, 2, 2)), 1.0))
    # 3D: A=(1,1,3) box 3*3*1 = 9, B=(3,3,1) box 1*1*3 = 3, overlap 1*1*1 = 1 -> 11.
    check("3D two points = 11", close(S.hypervolume([(1, 1, 3), (3, 3, 1)], (4, 4, 4)), 11.0))
    check("3D order does not matter", close(S.hypervolume([(3, 3, 1), (1, 1, 3)], (4, 4, 4)), 11.0))

    # Main example, reference = the limits (mass 200, displacement 0.10, safety factor 1.5).
    # Boxes (reference minus point): D1 50*0.02*0.5 = 0.5, D2 20*0.05*0.3 = 0.3, D7 40*0.01*0.4 = 0.16.
    # D7's box lies inside D1's. D1 and D2 overlap in 20*0.02*0.3 = 0.12. Union = 0.5 + 0.3 - 0.12 = 0.68.
    rk = S.score_designs(ALL, S.default_objectives(), LIMITS)
    check("reference from the limits", S.reference_from_limits(S.default_objectives(), LIMITS) == {"mass": 200.0, "displacement": 0.10, "safety_factor": 1.5})
    check("front hypervolume = 0.68", close(S.front_hypervolume(rk), 0.68))
    check("dominated D7 does not change it", close(S.front_hypervolume(S.score_designs([D1, D2], S.default_objectives(), LIMITS)), 0.68))
    check("infeasible and failed designs do not change it", close(S.front_hypervolume(S.score_designs([D1, D2, D3, D4, D5, D6], S.default_objectives(), LIMITS)), 0.68))
    check("one design: its own box = 0.5", close(S.front_hypervolume(S.score_designs([D1], S.default_objectives(), LIMITS)), 0.5))
    check("no feasible design: hypervolume 0", S.front_hypervolume(S.score_designs([D3, D4], S.default_objectives(), LIMITS)) == 0.0)
    # Normalized by the box from the ideal (mass 100, displacement 0, safety factor 3.0) to the reference:
    # 100 * 0.10 * 1.5 = 15 -> 0.68 / 15.
    check("normalized hypervolume = 0.68 / 15",
          close(S.front_hypervolume(rk, ideal={"mass": 100, "displacement": 0.0, "safety_factor": 3.0}), 0.68 / 15))
    # Explicit reference: mass 300, displacement 0.20, safety factor 1.0 -> boxes get bigger; D1 alone:
    # (300-150)*(0.20-0.08)*(2.0-1.0) = 150*0.12*1 = 18.
    check("explicit reference point",
          close(S.front_hypervolume(S.score_designs([D1], S.default_objectives(), LIMITS),
                                    reference={"mass": 300, "displacement": 0.20, "safety_factor": 1.0}), 18.0))
    # An objective with no limit needs an explicit reference.
    raised = False
    try:
        S.reference_from_limits([S.Objective("stiffness", "max")], LIMITS)
    except ValueError:
        raised = True
    check("an objective without a limit raises when no reference is given", raised)


def adapters() -> None:
    rec_dict = {"design_id": "x", "status": "success", "fidelity": "coarse",
                "metrics": {"mass_g": 150, "max_disp_mm": 0.08, "safety_factor": 2.0, "stiffness_n_per_mm": 1000}}
    d = S.design_from_record(rec_dict)
    check("design from a dict record", d.design_id == "x" and d.status == "success" and d.fidelity == "coarse"
          and d.metrics["mass"] == 150 and d.metrics["displacement"] == 0.08 and d.metrics["safety_factor"] == 2.0
          and d.metrics["stiffness"] == 1000)
    rec_obj = SimpleNamespace(design_id="y", status="failed", fidelity=None,
                              metrics=SimpleNamespace(mass_g=150, max_disp_mm=0.08, safety_factor=2.0, stiffness_n_per_mm=1000))
    d2 = S.design_from_record(rec_obj)
    check("design from an object record", d2.design_id == "y" and d2.metrics["mass"] == 150 and d2.metrics["safety_factor"] == 2.0)
    d3 = S.design_from_record({"design_id": "z", "status": "failed", "metrics": None})
    check("a record with no metrics gives None values and stays unscored",
          d3.metrics["mass"] is None and not S.check_limits(d3, LIMITS).scored)
    km = {**S.KEYMAP, "mass": "m"}
    d4 = S.design_from_record({"design_id": "k", "status": "success", "metrics": {"m": 7}}, km)
    check("a replaced keymap entry is used", d4.metrics["mass"] == 7)
    rec_ok = S.design_from_record(rec_dict)
    rk = S.score_designs([rec_ok], S.default_objectives(), S.default_limits(0.10, 200.0, 1.5))
    check("a record scores like a hand-made design", rk.get("x").feasible and rk.get("x").fidelity == "coarse")
    check("report as a dict for a snapshot", S.check_limits(D3, LIMITS).as_dict()["feasible"] is False
          and len(S.check_limits(D3, LIMITS).as_dict()["limits"]) == 3)


def validation() -> None:
    bad = []
    for fn in (lambda: S.Limit("mass", "equal", 1.0), lambda: S.Objective("mass", "up"),
               lambda: S.Objective("mass", "min", -1.0),
               lambda: S.score_designs([D1], S.default_objectives(0.0, 0.0, 0.0), LIMITS)):
        try:
            fn()
            bad.append(False)
        except ValueError:
            bad.append(True)
    check("bad limit kind, bad sense, negative weight and all-zero weights are rejected", all(bad))


def config() -> None:
    objs = [{"metric": "mass", "sense": "min"},
            {"metric": "displacement", "sense": "min"},
            {"metric": "safety_factor", "sense": "max"}]
    lims = [{"metric": "displacement", "kind": "max", "value": 0.10},
            {"metric": "mass", "kind": "max", "value": 200.0},
            {"metric": "safety_factor", "kind": "min", "value": 1.5}]
    cfg = S.config_from_dict({"_note": "ignored", "objectives": objs, "limits": lims})
    check("config: omitted weights are 1.0 and the result equals the default setup",
          cfg.objectives[0].weight == 1.0 and cfg.score(ALL).ids() == ["D1", "D2", "D7", "D3", "D4", "D5", "D6"])

    weighted = [{**o, "weight": w} for o, w in zip(objs, (0.1, 0.8, 0.1))]
    cfg_w = S.config_from_dict({"objectives": weighted, "limits": lims})
    check("config: weights 0.1, 0.8, 0.1 put D2 ahead of D1", cfg_w.score(ALL).ids()[:3] == ["D2", "D1", "D7"])

    check("config: hypervolume falls back to the limits (0.68)", close(cfg.hypervolume(cfg.score(ALL)), 0.68))
    cfg_r = S.config_from_dict({"objectives": objs, "limits": lims,
                                "reference": {"mass": 300, "displacement": 0.20, "safety_factor": 1.0}})
    check("config: explicit reference is used (18)", close(cfg_r.hypervolume(cfg_r.score([D1])), 18.0))

    only_mass = [{"metric": "mass", "sense": "min", "weight": 1.0},
                 {"metric": "displacement", "sense": "min", "weight": 0.0},
                 {"metric": "safety_factor", "sense": "max", "weight": 0.0}]
    cfg_b = S.config_from_dict({"objectives": only_mass, "limits": lims, "bounds": {"mass": [100, 200]}})
    check("config: bounds are used (D1 = 0.5)", close(cfg_b.score(ALL).get("D1").tchebycheff, 0.5))

    def rejected(d) -> bool:
        try:
            S.config_from_dict(d)
        except ValueError:
            return True
        return False

    check("config: unknown metric name rejected",
          rejected({"objectives": [{"metric": "weight", "sense": "min"}], "limits": []}))
    check("config: unknown top-level key rejected", rejected({"objectives": objs, "objective": objs}))
    check("config: no objectives rejected", rejected({"objectives": [], "limits": lims}))
    check("config: bounds must be a pair", rejected({"objectives": objs, "bounds": {"mass": [100]}}))

    path = Path(__file__).resolve().parent / "scoring_config.json"
    shipped = S.load_config(str(path))
    check("shipped scoring_config.json loads with 3 objectives and 3 limits",
          len(shipped.objectives) == 3 and len(shipped.limits) == 3)
    check("shipped config gives the same fronts as the default setup",
          shipped.score(ALL).fronts == [["D1", "D2"], ["D7"], ["D3"], ["D4"], ["D5"]])


def demo() -> None:
    rk = S.score_designs(ALL, S.default_objectives(), LIMITS)
    print(f"{'rank':>4} {'id':<4} {'front':>5} {'feasible':<8} {'violation':>9} {'tcheb':>7}")
    for e in rk.entries:
        print(f"{str(e.rank or '-'):>4} {e.design_id:<4} {str(e.front if e.front is not None else '-'):>5} "
              f"{str(e.feasible):<8} {('-' if e.violation is None else format(e.violation, '.4f')):>9} "
              f"{('-' if e.tchebycheff is None else format(e.tchebycheff, '.4f')):>7}")
    print("fronts:", rk.fronts)
    print("hypervolume (reference = limits):", round(S.front_hypervolume(rk), 6))


def offline() -> int:
    violations()
    fronts_and_ranking()
    tcheb()
    hv()
    adapters()
    validation()
    config()
    passed = sum(1 for _, ok in _results if ok)
    print(f"offline: {passed} of {len(_results)} passed")
    return 0 if passed == len(_results) else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "offline"
    if cmd == "offline":
        sys.exit(offline())
    elif cmd == "demo":
        demo()
    else:
        print(__doc__)
        sys.exit(2)
