"""Step 4 checks. Run from the repo root.

  python step4_test.py offline          made-up solver files: equilibrium, singularity filter, parsing
  python step4_test.py cases            solve three parts with hand calculations, plus one sharp corner
  python step4_test.py cases bar        one case only: bar, cantilever, plate or corner
"""
import argparse, json, pathlib, sys, tempfile

import cadquery as cq
import numpy as np

from converge import check_convergence, still_climbing
from faces import describe_faces
from results import compute_metrics
from sim_job import MATERIALS, auto_singular_radius, hole_diameter_mm

OUT = pathlib.Path("runs/step4")
STEEL = MATERIALS["steel_generic"]
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))


# ---------------- offline: hand-made solver files ----------------
def fake_files(d, reaction, stresses=(500.0, 40.0, 20.0)):
    """Three nodes at x = 0 (held), 2 and 10 mm, with the given uniaxial stresses."""
    def block(title, rows):
        return [f" {title} and time  0.1000000E+01", ""] + rows + [""]
    dat = (block("displacements (vx,vy,vz) for set NALL", [f"{i} 0.0 0.0 {-0.001 * i}" for i in (1, 2, 3)])
           + block("displacements (vx,vy,vz) for set LOAD", ["3 0.0 0.0 -0.003"])
           + block("stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EALL", ["1 1 30 0 0 0 0 0"])
           + block("total force (fx,fy,fz) for set SUPPORT", [" ".join(map(str, reaction))]))
    (d / "job.dat").write_text("\n".join(dat))
    frd = [" -4  STRESS      6    1", " -5  SXX         1    4    1    1"]
    frd += [f" -1{i:10d}{s:12.5E}" + f"{0:12.5E}" * 5 for i, s in enumerate(stresses, start=1)]
    (d / "job.frd").write_text("\n".join(frd + [" -3"]) + "\n")
    np.savez(d / "job.nodes.npz", ids=np.array([1, 2, 3]),
             xyz=np.array([[0.0, 0, 0], [2.0, 0, 0], [10.0, 0, 0]]), support=np.array([1]))
    return d / "job.dat", d / "job.frd", d / "job.nodes.npz"


def offline(_):
    def run(reaction, radius=3.0):
        d = pathlib.Path(tempfile.mkdtemp())
        return compute_metrics(*fake_files(d, reaction), STEEL, 1000.0, (0, 0, -100),
                               singular_radius_mm=radius)
    good = run((0, 0, 100))
    m = good.get("metrics", {})
    check("balanced reactions succeed", good["ok"], good.get("error", ""))
    check("raw peak is 500 MPa", abs(m.get("peak_stress_mpa", 0) - 500) < 1e-6)
    check("design stress is 20 MPa with a 3 mm radius", abs(m.get("design_stress_mpa", 0) - 20) < 1e-6)
    check("safety factor uses design stress (250/20)", abs(m.get("safety_factor", 0) - 12.5) < 1e-6)
    check("a 1 mm radius keeps the 40 MPa node",
          abs(run((0, 0, 100), 1.0)["metrics"]["design_stress_mpa"] - 40) < 1e-6)
    check("radius 0 excludes nothing",
          abs(run((0, 0, 100), 0)["metrics"]["design_stress_mpa"] - 500) < 1e-6)
    check("0.05% reaction error passes", run((0, 0, 100.05))["ok"])
    check("1% reaction error fails the run", not run((0, 0, 99))["ok"])
    check("NaN reaction fails the run", not run((0, 0, float("nan")))["ok"])
    check("radius covering the whole part fails the run", not run((0, 0, 100), 50)["ok"])
    h = (5.0, 10 / 3, 2.5)
    check("measured sharp-corner stresses count as still climbing", still_climbing(h, (40.50, 44.32, 47.34)))
    check("shrinking steps count as settling", not still_climbing(h, (40.0, 46.0, 48.0)))
    check("a rise under 2% is treated as noise", not still_climbing(h, (56.0, 57.0, 57.8)))

    print("singular radius from the support hole size")
    cyl = lambda n, ext: {"face": n, "type": "Cylinder", "extent_mm": ext}
    table = [cyl(1, [6.5, 6.5, 10]), cyl(2, [10, 12, 10]), {"face": 3, "type": "Plane", "extent_mm": [0, 60, 70]}]
    check("diameter of a full bore", hole_diameter_mm(table[0]) == 6.5)
    check("diameter of a 10 mm hole in a 12 mm long face", hole_diameter_mm(table[1]) == 10)
    check("1.5 x the radius of a 6.5 mm hole is 4.875 mm", auto_singular_radius(table, [1]) == (4.875, "hole"))
    check("the largest support hole counts", auto_singular_radius(table, [1, 2]) == (7.5, "hole"))
    check("flat supports keep 3 mm", auto_singular_radius(table, [3]) == (3.0, "default"))
    check("a mix of flat and hole supports uses the hole", auto_singular_radius(table, [1, 3]) == (4.875, "hole"))
    check("the factor can be changed", auto_singular_radius(table, [1], 1.0) == (3.25, "hole"))


# ---------------- cases with hand calculations ----------------
def bar():
    return cq.Workplane("XY").box(100, 10, 10, centered=(False, True, True))

def plate():
    p = cq.Workplane("XY").box(120, 40, 5, centered=(False, True, True))
    return p.cut(cq.Workplane("XY", origin=(60, 0, -10)).circle(5).extrude(20))

def corner():
    leg = cq.Workplane("XY").box(10, 10, 50, centered=(False, True, False))
    arm = cq.Workplane("XY", origin=(0, 0, 40)).box(60, 10, 10, centered=(False, True, False))
    return leg.union(arm).clean()

def cantilever_hand():
    P, L, b, h, r = 100.0, 100.0, 10.0, 10.0, 3.0
    E, nu = STEEL["E_mpa"], STEEL["nu"]
    I, A, G = b * h ** 3 / 12, b * h, E / (2 * (1 + nu))
    kappa = 10 * (1 + nu) / (12 + 11 * nu)                 # shear factor, rectangle
    disp = P * L ** 3 / (3 * E * I) + P * L / (kappa * G * A)
    stress = 6 * P * (L - r) / (b * h ** 2)                # bending stress r mm from the root
    return disp, stress

def plate_hand():
    F, W, t, d = 5000.0, 40.0, 5.0, 10.0
    x = d / W
    kt = 3 - 3.13 * x + 3.66 * x ** 2 - 1.53 * x ** 3     # finite-width plate with a central hole
    return kt * F / ((W - d) * t)

def cases_table():
    bar_stress = 1000.0 / 100.0                                  # F / A
    bar_disp = 1000.0 * 100.0 / (100.0 * STEEL["E_mpa"])         # F L / (A E)
    cd, cs = cantilever_hand()
    return {
        # name: (part, support (axis, value), load (axis, value), force, {metric: (hand, tolerance)})
        "bar": (bar, ("x", 0), ("x", 100), (1000, 0, 0),
                {"max_disp_mm": (bar_disp, 0.025), "design_stress_mpa": (bar_stress, 0.06)}),
        "cantilever": (bar, ("x", 0), ("x", 100), (0, 0, -100),
                       {"max_disp_mm": (cd, 0.015), "design_stress_mpa": (cs, 0.06)}),
        "plate": (plate, ("x", 0), ("x", 120), (5000, 0, 0),
                  {"design_stress_mpa": (plate_hand(), 0.07)}),
        "corner": (corner, ("z", 0), ("x", 60), (0, 0, -100), {}),
    }

def end_face(faces, axis, value):
    k = "xyz".index(axis)
    hits = [f["face"] for f in faces if f["type"] == "Plane"
            and abs(f["center_mm"][k] - value) < 0.1 and f["extent_mm"][k] < 0.1]
    if len(hits) != 1:
        raise RuntimeError(f"expected one face at {axis}={value}, found {hits}")
    return hits

def cases(a):
    OUT.mkdir(parents=True, exist_ok=True)
    table, report = cases_table(), {}
    for name in ([a.case] if a.case else table):
        make, sup, load, force, expect = table[name]
        step = OUT / f"{name}.step"
        shape = make()
        cq.exporters.export(shape, str(step))
        faces = describe_faces(step)["faces"]
        c = check_convergence(step, shape.val().Volume(), end_face(faces, *sup), end_face(faces, *load),
                              force, timeout_s=600)
        print(f"\n{name}")
        if not c["ok"]:
            check("all levels solve", False, c["error"])
            continue
        for r in c["rows"]:
            print(f"  {r['fidelity']:7s} tets {r['n_tets']:7d}  disp {r['max_disp_mm']:.6f}  "
                  f"design {r['design_stress_mpa']:8.2f}  peak {r['peak_stress_mpa']:8.2f}  SF {r['safety_factor']:.2f}")
        print(f"  verdict {c['verdict']}  (disp change {c['disp_change']:.2%}, stress change {c['stress_change']:.2%})")
        fine = c["rows"][-1]
        for key, (hand, tol) in expect.items():
            err = fine[key] / hand - 1
            check(f"{key}: hand {hand:.6g}, fine {fine[key]:.6g} ({err:+.1%}, allowed {tol:.1%})", abs(err) <= tol)
        if name == "corner":
            check("sharp inside corner is flagged stress_not_converged", c["verdict"] == "stress_not_converged")
        else:
            check("verdict is converged", c["verdict"] == "converged")
        report[name] = {k: c[k] for k in ("verdict", "disp_change", "stress_change", "rows")}
    (OUT / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("offline").set_defaults(fn=offline)
    p = sub.add_parser("cases")
    p.add_argument("case", nargs="?", choices=["bar", "cantilever", "plate", "corner"])
    p.set_defaults(fn=cases)
    args = ap.parse_args()
    args.fn(args)
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    sys.exit(0 if all(RESULTS) else 1)
