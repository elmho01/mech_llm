"""Step 2 test briefs. Put this file and briefs.json in the mech_llm repo root.

  python step2_test.py keys                      check face keys on 3 reference parts
  python step2_test.py calibrate --jobs 4        run the reference sweep, write levels.json
  python step2_test.py show [CASE]               print case inputs and expected outputs
  python step2_test.py score FAMILY part.step    score any STEP file against a family
  python step2_test.py params CASE -n 5          inactive mode: LLM generates parameters, check them
  python step2_test.py brief CASE brief.json     check a brief produced by your own intake
  python step2_test.py llm CASE -n 5             parameters (if any missing), build, score
"""
import argparse, itertools, json, math, pathlib, re, sys, threading
from concurrent.futures import ThreadPoolExecutor

import cadquery as cq
from faces import describe_faces
from sim_job import run_simulation, MATERIALS

HERE = pathlib.Path(__file__).parent
DATA = json.loads((HERE / "briefs.json").read_text())
FAM = DATA["families"]
CASES = {c["id"]: c for c in DATA["cases"]}
LEVELS = HERE / "levels.json"
OUT = pathlib.Path("runs/step2")
AX = "xyz"
OCC_LOCK = threading.Lock()   # CadQuery's STEP reader is not safe to call from several threads


# ---------------- reference parts (never put these in a prompt) ----------------
def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))

def prism(pts_xz, y0, y1):
    return cq.Workplane("XZ", origin=(0, y1, 0)).polyline(pts_xz).close().extrude(y1 - y0)

def cyl(p0, axis, d, length):
    return cq.Workplane().add(cq.Solid.makeCylinder(d / 2, length, cq.Vector(*p0), cq.Vector(*axis)))

def wall_holes(part, depth):
    for y in (-20, 20):
        for z in (-12, -58):
            part = part.cut(cyl((-1, y, z), (1, 0, 0), 6.5, depth + 1))
    return part

def wall_bracket(t_wall=6, web=12, depth=70, cut=0.0):
    part = box(0, t_wall, -30, 30, -70, 0)
    profile = [(0, 0), (100, 0), (100, -24), (82, -24), (t_wall, -depth), (0, -depth)]
    part = part.union(prism(profile, -web / 2, web / 2))
    if cut > 0:
        tri = [(t_wall + 6, -10), (t_wall + 6 + 62 * cut, -10), (t_wall + 6, -10 - (depth - 22) * cut)]
        part = part.cut(prism(tri, -web, web))
    return wall_holes(part, t_wall + 1).cut(cyl((90, -40, -12), (0, 1, 0), 10, 80))

def deck_bridge(deck=8, leg=8, width=40, gusset=0, foot=6):
    xo = 40 + leg
    part = box(-xo, xo, -width / 2, width / 2, 40 - deck, 40)
    for s in (-1, 1):
        a, b = sorted((s * 40, s * xo))
        part = part.union(box(a, b, -width / 2, width / 2, 0, 40))
        a, b = sorted((s * 40, s * 80))
        part = part.union(box(a, b, -25, 25, 0, foot))
        if gusset:
            part = part.union(prism([(s * (xo - 1), foot - 1), (s * 61, foot - 1), (s * (xo - 1), 32)], -4, 4))
        for y in (-15, 15):
            part = part.cut(cyl((s * 70, y, -1), (0, 0, 1), 6.5, foot + 2))
    return part

def pull_lug(base=6, base_h=25, thick=10, root_h=18):
    part = box(0, base, -20, 20, -base_h, base_h)
    profile = [(base - 1, root_h), (60, 11), (71, 11), (71, -11), (60, -11), (base - 1, -root_h)]
    return part.union(prism(profile, -thick / 2, thick / 2)).cut(cyl((60, -30, 0), (0, 1, 0), 12, 60))

def solid_envelope(family):
    """Fill the whole allowed space. Used to place the infeasible deflection limit."""
    if family == "wall_bracket":
        return wall_holes(box(0, 100, -30, 30, -80, 0), 20).cut(cyl((90, -40, -12), (0, 1, 0), 10, 80))
    if family == "deck_bridge":
        part = box(-80, 80, -25, 25, 0, 40).cut(box(-40, 40, -30, 30, -1, 20))
        for s in (-1, 1):
            for y in (-15, 15):
                part = part.cut(cyl((s * 70, y, -1), (0, 0, 1), 6.5, 42))
        return part
    return box(0, 75, -20, 20, -30, 30).cut(cyl((60, -30, 0), (0, 1, 0), 12, 60))

BUILDERS = {"wall_bracket": wall_bracket, "deck_bridge": deck_bridge, "pull_lug": pull_lug}
SWEEPS = {
    "wall_bracket": dict(t_wall=[4, 6, 9], web=[8, 14, 22, 30], depth=[62, 78], cut=[0.0, 0.6]),
    "deck_bridge": dict(deck=[5, 8, 12, 18], leg=[5, 10], width=[38, 50], gusset=[0, 1]),
    "pull_lug": dict(base=[4, 8], base_h=[20, 30], thick=[6, 10, 16], root_h=[13, 20, 28]),
}


# ---------------- answer keys ----------------
def resolve(faces, rule, tol=0.6):
    """Face numbers matching an answer-key rule, and whether the count is allowed."""
    hits = set()
    for r in rule["any_of"]:
        for f in faces:
            if f["type"] == r["type"] and all(
                    abs(f[key][AX.index(a)] - v) <= tol
                    for key in ("center_mm", "extent_mm") for a, v in r.get(key, {}).items()):
                hits.add(f["face"])
    lo, hi = rule["count"]
    return sorted(hits), lo <= len(hits) <= hi

def geometry_checks(family, step):
    f = FAM[family]
    with OCC_LOCK:
        shape = cq.importers.importStep(str(step))
        solid, bb = shape.val(), shape.val().BoundingBox()
        got = {"x": (bb.xmin, bb.xmax), "y": (bb.ymin, bb.ymax), "z": (bb.zmin, bb.zmax)}
        checks = {"one_valid_solid": len(shape.solids().vals()) == 1 and solid.isValid(),
                  "inside_envelope": all(got[a][0] >= lo - 0.5 and got[a][1] <= hi + 0.5
                                         for a, (lo, hi) in f["envelope_mm"].items())}
        checks["keep_out_empty"] = all(
            sum(s.Volume() for s in shape.intersect(box(*k["x"], *k["y"], *k["z"])).solids().vals()) < 1.0
            for k in f["keep_out_mm"])
        volume = solid.Volume()
    t = describe_faces(step)
    if not t["ok"]:
        raise RuntimeError(t["error"])
    picked = {}
    for role in ("support", "load"):
        picked[role], checks[f"{role}_faces_found"] = resolve(t["faces"], f["faces"][role])
    return checks, picked, volume

def evaluate(family, step, fidelity="coarse"):
    f = FAM[family]
    checks, picked, volume = geometry_checks(family, step)
    out = {"checks": checks, "faces": picked,
           "mass_g": volume * MATERIALS[f["material"]]["density_t_mm3"] * 1e6,
           "max_disp_mm": None, "safety_factor": None, "error": None}
    if not (checks["support_faces_found"] and checks["load_faces_found"]):
        out["error"] = "face key did not resolve, not simulated"
        return out
    r = run_simulation(step, volume, picked["support"], picked["load"], f["load_force_n"],
                       f["material"], support_dofs=tuple(f["support_dofs"]), fidelity=fidelity,
                       workdir=pathlib.Path(step).with_suffix("").as_posix() + f"_{fidelity}",
                       timeout_s=300)
    if r["status"] != "success":
        out["error"] = f"{r['stage']}: {r['error']}"
    else:
        out["max_disp_mm"] = r["metrics"]["max_disp_mm"]
        out["safety_factor"] = r["metrics"]["safety_factor"]
    return out

def export(shape, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(shape, str(path))
    return path

def meets(res, limits, family):
    return (res["error"] is None and all(res["checks"].values())
            and res["mass_g"] <= limits["max_mass_g"]
            and res["max_disp_mm"] <= limits["max_disp_mm"]
            and res["safety_factor"] >= FAM[family]["min_safety_factor"])

def verdicts(res, family):
    if not LEVELS.exists():
        return "no levels.json yet (run calibrate)"
    lv = json.loads(LEVELS.read_text())[family]
    return {name: meets(res, lim, family) for name, lim in lv.items()}


# ---------------- inactive mode: LLM-generated parameters ----------------
FIELDS = ["envelope", "interfaces", "keep_out", "load", "material", "max_disp_mm",
          "max_mass_g", "min_safety_factor", "priorities"]

PARAM_SYSTEM = """You turn a mechanical part request into a complete design brief.
Nobody will answer questions. For every parameter the request does not give, choose a
sensible value yourself from the part's function and mark it "assumed". Copy parameters
the request does give without changing them and mark them "stated".
Units are mm, N, MPa and grams.
Return only one JSON object with these keys. Each key holds {"value": ..., "source": "stated" or "assumed"}.
  envelope           {"x": [min, max], "y": [min, max], "z": [min, max]}
  interfaces         string: every mounting and load feature, with sizes and positions
  keep_out           list of {"x": [min, max], "y": [min, max], "z": [min, max]}, may be empty
  load               [fx, fy, fz] total force in N
  material           one of: """ + ", ".join(MATERIALS) + """
  max_disp_mm        number
  max_mass_g         number
  min_safety_factor  number
  priorities         {"mass": weight, "stiffness": weight}, weights sum to 1"""

def assumed_fields(case):
    """Fields the LLM has to generate. Accepts both key names used in briefs.json."""
    e = case["expected"]
    return e["inactive_generates_as_assumed"] if "inactive_generates_as_assumed" in e else e["inactive_tags_assumed"]

def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return json.loads(text[text.index("{"):text.rindex("}") + 1])

def generate_params(case, seed, model=None, temperature=0.4):
    import llm            # --model overrides the model name within the intake role's backend
    r = llm.complete("intake", [
        {"role": "system", "content": PARAM_SYSTEM},
        {"role": "user", "content": FAM[case["family"]]["frame"] + "\n\n" + render(case)}],
        model=model, temperature=temperature, seed=seed)
    usage = {"prompt_tokens": r.input_tokens, "completion_tokens": r.output_tokens}
    return r.text, usage

def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

def is_box(v):
    return (isinstance(v, dict) and set(v) == set(AX) and all(
        isinstance(p, list) and len(p) == 2 and all(map(is_num, p)) and p[0] < p[1] for p in v.values()))

def well_formed(field, v):
    if field == "envelope":
        return is_box(v)
    if field == "interfaces":
        return isinstance(v, str) and bool(v.strip())
    if field == "keep_out":
        return isinstance(v, list) and all(map(is_box, v))
    if field == "load":
        return isinstance(v, list) and len(v) == 3 and all(map(is_num, v)) and any(v)
    if field == "material":
        return isinstance(v, str) and v in MATERIALS
    if field == "priorities":
        return (isinstance(v, dict) and set(v) == {"mass", "stiffness"} and all(map(is_num, v.values()))
                and min(v.values()) >= 0 and abs(sum(v.values()) - 1) < 0.01)
    return is_num(v) and v > 0

def hidden_spec(case):
    f = FAM[case["family"]]
    lim = json.loads(LEVELS.read_text())[case["family"]][case["level"]]
    return {"envelope": f["envelope_mm"], "interfaces": f["interfaces"], "keep_out": f["keep_out_mm"],
            "load": f["load_force_n"], "material": f["material"],
            "max_disp_mm": lim["max_disp_mm"], "max_mass_g": lim["max_mass_g"],
            "min_safety_factor": f["min_safety_factor"], "priorities": f["priorities"]}

def same(a, b):
    if is_num(a) and is_num(b):
        return abs(a - b) <= 0.005 * abs(b) + 1e-9
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(b, dict):
        return isinstance(a, dict) and set(a) == set(b) and all(same(a[k], b[k]) for k in b)
    return a == b

def check_brief(case, brief):
    """Expected output of inactive intake. Returns (failures, comparison with the hidden spec)."""
    missing = assumed_fields(case)
    truth, failures, compare = hidden_spec(case), [], {}
    for k in FIELDS:
        item = brief.get(k)
        if not isinstance(item, dict) or "value" not in item or "source" not in item:
            failures.append(f"{k}: missing, or not in value/source form")
            continue
        v, src = item["value"], item["source"]
        if not well_formed(k, v):
            failures.append(f"{k}: badly formed value {v!r}")
            continue
        if k == "keep_out" and not truth[k] and k not in missing:
            if v and src != "assumed":
                failures.append(f"{k}: claims a keep-out zone the request never gave")
            elif v:                    # allowed as an assumption, but worth reading
                compare[k] = {"got": v, "hidden": truth[k], "source": src}
            continue
        want = "assumed" if k in missing else "stated"
        if src != want:
            failures.append(f"{k}: tagged {src!r}, expected {want!r}")
        if k == "interfaces":          # free text, read it yourself
            compare[k] = {"got": v, "hidden": truth[k], "source": src}
        elif k not in missing:
            if not same(v, truth[k]):
                failures.append(f"{k}: stated value changed to {v!r}, expected {truth[k]!r}")
        else:                          # generated: no single right answer, report the gap
            compare[k] = {"got": v, "hidden": truth[k]}
    return failures, compare

def need_levels():
    if not LEVELS.exists():
        raise SystemExit("run calibrate first")

# ---------------- commands ----------------
def cmd_keys(_):
    bad = 0
    for name, make in BUILDERS.items():
        res = evaluate(name, export(make(), OUT / "keys" / f"{name}.step"))
        exp = FAM[name]["reference_expected"]
        rows = [(k, "True", v, v) for k, v in res["checks"].items()]
        for role in ("support", "load"):
            n = len(res["faces"][role])
            rows.append((f"{role} face count", exp[f"{role}_faces"], n, n == exp[f"{role}_faces"]))
        for key, tol in (("mass_g", 0.01), ("max_disp_mm", 0.05)):
            got = res[key]
            if exp[key] is None:
                rows.append((key, "(record it)", got, got is not None))
            else:
                rows.append((key, exp[key], got, got is not None and abs(got - exp[key]) <= tol * exp[key]))
        print(f"\n{name}   faces {res['faces']}   SF {res['safety_factor']}   {res['error'] or ''}")
        for label, want, got, ok in rows:
            bad += not ok
            got = round(got, 4) if isinstance(got, float) else got
            print(f"  {'PASS' if ok else 'FAIL'}  {label:22s} expected {want}  got {got}")
    print(f"\n{bad} failed checks")
    return 1 if bad else 0

def round_up(x, digits=3):
    q = 10 ** (math.floor(math.log10(x)) - digits + 1)
    return round(math.ceil(x / q) * q, 10)

def pick_levels(rows, solid_disp, sf_min):
    ok = [r for r in rows if r["safety_factor"] >= sf_min]
    if len(ok) < 10:
        raise SystemExit(f"only {len(ok)} reference parts meet SF {sf_min}; check the sweep")
    m = sorted(r["mass_g"] for r in ok)
    d = sorted(r["max_disp_mm"] for r in ok)

    def joint(target):          # equal percentile on both limits until `target` of the sweep passes
        for k in range(len(ok)):
            M, D = m[k], d[k]
            if sum(r["mass_g"] <= M and r["max_disp_mm"] <= D for r in ok) >= target * len(rows):
                return {"max_mass_g": round_up(M), "max_disp_mm": round_up(D)}
        return {"max_mass_g": round_up(m[-1]), "max_disp_mm": round_up(d[-1])}

    knee = min(ok, key=lambda r: (max(m.index(r["mass_g"]), d.index(r["max_disp_mm"])),
                                  m.index(r["mass_g"]) + d.index(r["max_disp_mm"])))
    loose = joint(0.40)
    return {"loose": loose, "tight": joint(0.10),
            "near_infeasible": {"max_mass_g": round_up(knee["mass_g"] * 1.02),
                                "max_disp_mm": round_up(knee["max_disp_mm"] * 1.02)},
            "infeasible": {"max_mass_g": loose["max_mass_g"],
                           "max_disp_mm": float(f"{0.5 * solid_disp:.3g}")}}

def cmd_calibrate(a):
    levels = {}
    for name, grid in SWEEPS.items():
        combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
        # a tongue taller than its base plate leaves a 1 mm lip, which makes a huge mesh
        combos = [c for c in combos if c.get("root_h", 0) <= c.get("base_h", math.inf)]
        # build geometry one at a time, then simulate in parallel
        steps = [export(BUILDERS[name](**p), OUT / "sweep" / name / f"p{i:03d}.step")
                 for i, p in enumerate(combos)]
        print(f"{name}: {len(steps)} parts", flush=True)
        with ThreadPoolExecutor(a.jobs) as pool:
            results = list(pool.map(lambda s: evaluate(name, s), steps))
        rows = [dict(r, params=p) for p, r in zip(combos, results)
                if r["error"] is None and all(r["checks"].values())]
        for p, r in zip(combos, results):
            if r["error"] or not all(r["checks"].values()):
                print("  skipped", p, r["error"] or [k for k, v in r["checks"].items() if not v])
        solid = evaluate(name, export(solid_envelope(name), OUT / "sweep" / name / "solid.step"))
        if solid["max_disp_mm"] is None:
            raise SystemExit(f"{name}: solid envelope failed: {solid['error']} {solid['checks']}")
        levels[name] = pick_levels(rows, solid["max_disp_mm"], FAM[name]["min_safety_factor"])
        (OUT / "sweep" / f"{name}.json").write_text(json.dumps(rows, indent=1))
        best = min(r["max_disp_mm"] for r in rows)
        print(f"  solid envelope {solid['max_disp_mm']:.4g} mm, stiffest sweep part {best:.4g} mm")
        for lv, lim in levels[name].items():
            n = sum(meets(r, lim, name) for r in rows)
            print(f"  {lv:16s} {str(lim):48s} {n}/{len(rows)} reference parts pass")
        inf = sum(meets(r, levels[name]["infeasible"], name) for r in rows)
        print(f"  {'PASS' if inf == 0 and solid['max_disp_mm'] <= best else 'FAIL'}  infeasible level sanity check")
    LEVELS.write_text(json.dumps(levels, indent=1))
    print("wrote", LEVELS)

def render(case):
    if not LEVELS.exists():
        return case["input"]
    return case["input"].format(**json.loads(LEVELS.read_text())[case["family"]][case["level"]])

def cmd_show(a):
    for cid in ([a.case] if a.case else CASES):
        c = CASES[cid]
        print(f"\n== {cid}\nINPUT: {render(c)}\nEXPECTED: {json.dumps(c['expected'], indent=1)}")
        if LEVELS.exists():
            print("HIDDEN LIMITS:", json.loads(LEVELS.read_text())[c["family"]][c["level"]])

def cmd_score(a):
    res = evaluate(a.family, pathlib.Path(a.step))
    res["meets_level"] = verdicts(res, a.family)
    print(json.dumps(res, indent=2))

def cmd_brief(a):
    need_levels()
    failures, compare = check_brief(CASES[a.case], json.loads(pathlib.Path(a.file).read_text()))
    print(json.dumps({"failures": failures, "vs_hidden": compare}, indent=2))
    return 1 if failures else 0

def params_once(case, seed, model):
    try:
        text, usage = generate_params(case, seed, model)
        brief = parse_json(text)
        failures, compare = check_brief(case, brief)
        return brief, {"seed": seed, "failures": failures, "vs_hidden": compare, "usage": usage}
    except Exception as e:             # bad JSON or a failed call counts as a failed run
        return None, {"seed": seed, "failures": [f"no usable brief: {e!r}"]}

def cmd_params(a):
    need_levels()
    out = OUT / "params" / a.case
    out.mkdir(parents=True, exist_ok=True)
    passed = 0
    for i in range(a.n):
        brief, report = params_once(CASES[a.case], 12345 + 10 * i, a.model)
        (out / f"run{i}.json").write_text(json.dumps({"brief": brief, **report}, indent=2))
        print(json.dumps(report, indent=2))
        passed += not report["failures"]
    print(f"{passed}/{a.n} briefs pass; saved in {out}")
    return 0 if passed == a.n else 1

def cmd_llm(a):
    from repair_loop import run_design
    need_levels()
    c = CASES[a.case]
    lim = json.loads(LEVELS.read_text())[c["family"]][c["level"]]
    missing = assumed_fields(c)
    out = OUT / "llm" / a.case
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for i in range(a.n):
        seed = 12345 + 10 * i
        text, entry = FAM[c["family"]]["frame"] + "\n\n" + render(c), {}
        if missing:
            brief, report = params_once(c, seed, a.model)
            entry = {"brief": brief, "brief_report": report}
            if brief is None:
                summary.append({**entry, "built": False})
                print(json.dumps(summary[-1]), flush=True)
                continue
            assumed = {k: v["value"] for k, v in brief.items()
                       if isinstance(v, dict) and v.get("source") == "assumed" and "value" in v}
            text += "\n\nAssumed parameters, to be followed:\n" + json.dumps(assumed, indent=1)
        rec = run_design(text, workdir=str(out), seed=seed)
        entry.update(design=rec["design_id"], built=rec["status"] == "success")
        if entry["built"]:
            step = pathlib.Path(rec["script_path"]).with_suffix(".step")
            res = evaluate(c["family"], step)   # always scored against the hidden spec
            entry.update(res, meets_case=meets(res, lim, c["family"]))
        summary.append(entry)
        print(json.dumps(entry), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"built {sum(s['built'] for s in summary)}/{a.n}, "
          f"meets case {sum(s.get('meets_case', False) for s in summary)}/{a.n}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("keys").set_defaults(fn=cmd_keys)
    p = sub.add_parser("calibrate"); p.add_argument("--jobs", type=int, default=2); p.set_defaults(fn=cmd_calibrate)
    p = sub.add_parser("show"); p.add_argument("case", nargs="?", choices=list(CASES)); p.set_defaults(fn=cmd_show)
    p = sub.add_parser("score"); p.add_argument("family", choices=list(FAM)); p.add_argument("step"); p.set_defaults(fn=cmd_score)
    p = sub.add_parser("brief"); p.add_argument("case", choices=list(CASES)); p.add_argument("file"); p.set_defaults(fn=cmd_brief)
    for cmd, fn in (("params", cmd_params), ("llm", cmd_llm)):
        p = sub.add_parser(cmd); p.add_argument("case", choices=list(CASES))
        p.add_argument("-n", type=int, default=5); p.add_argument("--model", help="override the intake model")
        p.set_defaults(fn=fn)
    args = ap.parse_args()
    sys.exit(args.fn(args))