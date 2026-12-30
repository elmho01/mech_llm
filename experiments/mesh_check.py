"""Solves each successful design of a run on all three mesh levels and prints a table of them, one column per level.

    python experiments/mesh_check.py                       the designs checked in Inventor, in inventor_rnd1_complete/original/
    python experiments/mesh_check.py runs/experiment_v3_1/o2a/test3.mixed.r1 [more folders]
    python experiments/mesh_check.py --finer [folders]      only two finer levels, finer and finest
    python experiments/mesh_check.py --filleted [folders]    the filleted parts, from inventor_rnd1_complete/filleted/

The run folders are not changed. In the table, "meets limits" is against every limit the run held the design to (safety
factor, deflection, mass), and the PASS or FAIL above it is that of the finest solved mesh. "stress converged" is yes when the
design stress is within 10% of the one on the mesh before. The word above the table is that answer for the two finest
meshes: converged or CHANGING. Stress at a sharp inside corner may never settle: report such a design separately, or add
a fillet.
"""
import concurrent.futures
import json
import math
import pathlib
import sys
import tempfile
import types

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import scoring                                                    # noqa: E402
from core.loading import MATERIALS                                          # noqa: E402
from stages.prepare import (MESH_LEVELS, describe_faces, measure,           # noqa: E402
                            prepare_deck, save_prepared)
from stages.solve import solve_deck                                         # noqa: E402

TRIALS = ROOT / "inventor_rnd1_complete" / "original"   # checked when no folder is given
CHANGE = 0.10               # convergence percentage: stress that moves more than this between meshes has not converged
THREADS = 4                 # CPU threads of each solve
JOBS = 3                    # sim jobs running at once; solve_deck also holds solves back to fit the RAM
LEVELS = dict(MESH_LEVELS)  # the meshes to solve, coarse to fine
FINER = {"finer": {**MESH_LEVELS["fine"], "elements_across": 8},             # --finer solves these two instead
         "finest": {**MESH_LEVELS["fine"], "elements_across": 16, "node_budget": 2_200_000}}   # up to 35 GB


def read(path):
    return json.loads(path.read_text())


def final_solve(design, result):
    """The saved solve behind a design's result: it names the part, faces and load."""
    solves = [r for r in map(read, design.rglob("sim_record.json")) if r["status"] == "success"]
    record = next(r for r in solves if r["metrics"]["max_disp_mm"] == result["metrics"]["max_disp_mm"])
    if (design / "part.step").exists():         # a copied trial brings its own part
        record["inputs"]["step_path"] = str(design.resolve() / "part.step")
    return record


def filleted(record, design):
    """The same solve on the filleted part. Its faces are numbered anew: take those closest in place and size."""
    step = TRIALS.parent / "filleted" / f"{design.resolve().name}_filleted.step"
    if not step.exists():
        raise FileNotFoundError(f"export {step.name} from Inventor into {step.parent.name}/ first")
    faces = describe_faces(str(step))["faces"]
    old = {f["face"]: f for f in record["faces"]}
    place = lambda f: f["center_mm"] + f["extent_mm"]
    for key in ("support_faces", "load_faces"):
        record["inputs"][key] = [min((f for f in faces if f["type"] == old[n]["type"]),
                                     key=lambda f: math.dist(place(f), place(old[n])))["face"]
                                 for n in record["inputs"][key]]
    density = MATERIALS[record["inputs"]["material"]]["density_t_mm3"]
    record["metrics"]["mass_t"] = measure(str(step))["volume_mm3"] * density       # fillets change the volume
    record["inputs"]["step_path"], record["faces"] = str(step), faces
    return record


def required(design):
    """The limits the run held this design to, from its session log."""
    here = design.resolve()
    run = next(p for p in (here, *here.parents) if (p / "session.json").exists())    # with or without a round folder
    criteria = read(run / "session.json")["rounds"][0]["criteria"]
    return {key: criteria[key]["value"] for key in scoring.LIMIT_KEYS}


def solve_at(record, level):
    """The same part, faces and load on the mesh of this level."""
    inputs = record["inputs"]
    job = types.SimpleNamespace(support_dofs=inputs["support_dofs"], requirements=types.SimpleNamespace(
        load=inputs["load_force_n"], load_point=inputs.get("load_point", []), material=inputs["material"]))
    volume = record["metrics"]["mass_t"] / MATERIALS[inputs["material"]]["density_t_mm3"]
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        deck = prepare_deck(job, inputs["step_path"], volume, record["faces"], inputs, folder / "mesh",
                            **LEVELS[level], fidelity=level)
        if deck["stage"]:
            return deck
        save_prepared(folder, folder / "mesh", deck, volume)
        return solve_deck(folder, folder / "solve", timeout_s=4 * 3600, threads=THREADS)


def judge(solves, limits):
    """(convergence verdict, PASS or FAIL, the lines of the table) from a design's solves, coarse to fine."""
    columns, previous, notes, passes = [], None, [], "?"
    for level, r in zip(LEVELS, solves):
        seconds = sum(r["cost"].values())                       # meshing and solving, not waiting for free RAM
        if r["status"] != "success":
            columns.append([level, "-", "failed", "-", "-", "-", "-", f"{seconds:.0f}"])
            notes.append(f"{level} failed: {str(r['error'])[:200]}")
            continue
        m, nodes = r["metrics"], r["mesh"]["n_nodes"]
        report = scoring.check({**m, "mass_g": 1e6 * m["mass_t"]}, limits)
        ok = [c["ok"] for c in report["limits"]]
        passes = "PASS" if all(ok) else "FAIL"                  # the finest solved level has the last word
        notes += [f"{level} misses {c['metric']}: {c['value']:.3g} (limit {c['limit']:g})"
                  for c in report["limits"] if not c["ok"]]
        stress = m["design_stress_mpa"]
        change = None if previous is None else (stress - previous) / previous
        previous = stress
        columns.append([level, f"{nodes:,}", f"{stress:.1f}", "-" if change is None else f"{change:+.1%}",
                        "-" if change is None else "yes" if abs(change) <= CHANGE else "no",
                        f"{m['safety_factor']:.2f}", passes, f"{seconds:.0f}"])
    names = ["", "nodes", "stress (MPa)", "stress change", "stress converged", f"SF (min {limits['min_safety_factor']:g})",
             "meets limits", "time (s)"]
    lines = [f"{name:16s}" + "".join(f"{column[i]:>11s}" for column in columns) for i, name in enumerate(names)]

    before, last = solves[-2:]
    if before["status"] != "success" or last["status"] != "success":
        verdict = "NOT CHECKED"
    elif last["mesh"]["n_nodes"] < 1.2 * before["mesh"]["n_nodes"]:
        verdict = "NOT CHECKED"
        notes.append("the two finest meshes are nearly the same size")
    else:
        verdict = "converged" if columns[-1][4] == "yes" else "CHANGING"
    return verdict, passes, lines + notes


def main(folders, use_filleted=False):
    counts = {}

    def report(verdict, passes, design, lines):
        for key in (verdict, passes):
            counts[key] = counts.get(key, 0) + 1
        print(f"{verdict:11s} {passes:4s} {design}", *lines, sep="\n    ", flush=True)

    print(f"note: converged means stress within {CHANGE:.0%} of the mesh before")
    with concurrent.futures.ThreadPoolExecutor(JOBS) as pool:
        designs = []
        for folder in folders:
            for path in sorted(pathlib.Path(folder).rglob("result.json")):
                result = read(path)
                if result.get("status") != "success":
                    continue
                try:
                    record = final_solve(path.parent, result)
                    if use_filleted:
                        record = filleted(record, path.parent)
                except Exception as e:
                    report("NOT CHECKED", "?", path.parent, [f"no solve to repeat: {e!r}"[:200]])
                    continue
                designs.append((path.parent, [pool.submit(solve_at, record, level) for level in LEVELS]))
        for design, jobs in designs:
            try:
                verdict, passes, lines = judge([job.result() for job in jobs], required(design))
            except Exception as e:
                verdict, passes, lines = "NOT CHECKED", "?", [repr(e)[:200]]
            report(verdict, passes, design, lines)
    print("totals:", counts)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--finer" in args:
        args.remove("--finer")
        LEVELS.clear()
        LEVELS.update(FINER)
    use_filleted = "--filleted" in args
    if use_filleted:
        args.remove("--filleted")
    main(args or [TRIALS], use_filleted)
