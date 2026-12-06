"""Step 5 checks. Run from the repo root.

  python step5_test.py offline                      faked model and solver: code check and loop logic
  python step5_test.py show FAMILY                  print exactly what the setup agent is sent
  python step5_test.py score [FAMILY ...] -n 3      real setup model on reference parts, scored on the key
  python step5_test.py part FAMILY part.step        same for one STEP file, e.g. a Builder output
  python step5_test.py bores part.step              each cylinder's fitted axis and radius, and which faces join as one bore

score and part take --profile P, --no-solve, --max-attempts N and --no-schema.
The face keys are temporary test scaffolding. They are used only in this file, after the agent
has answered; setup_agent.py does not depend on them.
"""
import argparse, datetime, json, os, pathlib, sys, tempfile

import cadquery as cq

import ledger, llm
import step2_test as s2
from bores import expand, merge_bores, representatives, same_bore
from faces import describe_faces
from schemas import result_from_records
from setup_agent import (SYSTEM, face_table, SetupChoice, check_choice, doubt_message, far_supports, find_doubts,
                         long_bores, run_setup, unpicked_pieces, unpicked_twins, user_prompt)
from step3_test import make_job

OUT = pathlib.Path("runs/step5")
RESULTS = []

# reference parts with different shapes, and so different face numbers
VARIANTS = {
    "wall_bracket": [{}, dict(t_wall=9, web=22, depth=78, cut=0.6), dict(t_wall=4, web=30, depth=62, cut=0.0)],
    "deck_bridge": [{}, dict(deck=18, leg=5, width=50, gusset=1), dict(deck=5, leg=10, width=38, gusset=0)],
    "pull_lug": [{}, dict(base=8, base_h=30, thick=16, root_h=28), dict(base=4, base_h=20, thick=6, root_h=13)],
}


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"   {detail}"))


def job_for(family, **settings):
    return make_job(s2.CASES[f"{family}.full.tight"], **settings)[2]


# ---------------- scoring against the answer key ----------------
def score_choice(family, faces, picked):
    """picked: {"support_faces", "load_faces"} or None. Per role: True, False, or None
    when the key itself does not resolve on this part."""
    out = {}
    for role in ("support", "load"):
        key, resolved = s2.resolve(faces, s2.FAM[family]["faces"][role])
        got = set((picked or {}).get(f"{role}_faces") or [])
        hit = len(got & set(key))
        out[role] = {"key": key, "got": sorted(got), "exact": (got == set(key)) if resolved else None,
                     "recall": hit / len(key) if resolved else None,
                     "precision": (hit / len(got) if got else 0.0) if resolved else None}
    exact = [out[r]["exact"] for r in ("support", "load")]
    out["both_exact"] = None if None in exact else all(exact)
    out["interface_absent"] = any(not out[r]["key"] for r in ("support", "load"))
    return out


def run_scored(family, step, volume, a, design_id, seed):
    faces = describe_faces(step)
    if not faces["ok"]:
        raise RuntimeError(faces["error"])
    faces = faces["faces"]
    job = job_for(family, design_id=design_id, seed=seed)
    with ledger.tags(run_id="step5"):
        out = run_setup(job, step, volume, workdir=OUT / "setup" / design_id, profile=a.profile,
                        max_attempts=a.max_attempts, solve=not a.no_solve,
                        use_schema=not a.no_schema)
    first = next((r for r in out["attempts"] if r["support_faces"] is not None), None)
    sim = out["sim"] or {}
    entry = {"design_id": design_id, "family": family, "step": str(step), "seed": seed,
             "status": out["status"], "reason": out["reason"], "stage": out["stage"],
             "error": out["error"], "calls": len(out["attempts"]),
             "first": score_choice(family, faces, first),
             "final": score_choice(family, faces, out["choice"]),
             "outcomes": [r["outcome"] for r in out["attempts"]],
             "metrics": sim.get("metrics") if out["status"] == "success" else None}
    f = entry["final"]
    mark = lambda v: {True: "ok", False: "WRONG", None: "no key"}[v]
    print(f"  {design_id:28s} {out['status']:7s} support {mark(f['support']['exact']):6s} "
          f"load {mark(f['load']['exact']):6s} calls {entry['calls']}  {entry['outcomes']}")
    if f["both_exact"] is not True:
        for role in ("support", "load"):
            print(f"      {role}: key {f[role]['key']}  got {f[role]['got']}")
    if out["error"]:
        print(f"      {out['reason']}: {out['error'][:300]}")
    return entry


def summarize(entries):
    def rate(rows, pick):
        v = [pick(r) for r in rows if pick(r) is not None]
        return f"{sum(v)}/{len(v)}" if v else "-"
    print(f"\n{'family':14s} {'runs':>4s} {'first both':>10s} {'support':>8s} {'load':>8s} "
          f"{'both':>8s} {'success':>8s} {'calls':>6s}")
    families = sorted({e["family"] for e in entries})
    for name, rows in [(f, [e for e in entries if e["family"] == f]) for f in families] + [("TOTAL", entries)]:
        print(f"{name:14s} {len(rows):4d} {rate(rows, lambda e: e['first']['both_exact']):>10s} "
              f"{rate(rows, lambda e: e['final']['support']['exact']):>8s} "
              f"{rate(rows, lambda e: e['final']['load']['exact']):>8s} "
              f"{rate(rows, lambda e: e['final']['both_exact']):>8s} "
              f"{rate(rows, lambda e: e['status'] == 'success'):>8s} "
              f"{sum(e['calls'] for e in rows) / len(rows):6.1f}")
    reasons = [e["reason"] for e in entries if e["reason"]]
    if reasons:
        print("failures:", {r: reasons.count(r) for r in sorted(set(reasons))})


def save(entries, name):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(entries, indent=1))
    return OUT / name


# ---------------- commands ----------------
def cmd_show(a):
    step = s2.export(s2.BUILDERS[a.family](), OUT / "parts" / f"{a.family}_0.step")
    t = describe_faces(step)
    if not t["ok"]:
        raise SystemExit(t["error"])
    print("=== system ===\n" + SYSTEM + "\n\n=== user ===\n" + user_prompt(job_for(a.family), t["faces"]))
    print("\n=== answer key (never sent) ===")
    for role in ("support", "load"):
        print(role, s2.resolve(t["faces"], s2.FAM[a.family]["faces"][role]))


def cmd_score(a):
    families = a.family or list(VARIANTS)
    unknown = set(families) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"unknown family {sorted(unknown)}; use {list(VARIANTS)}")
    profile = a.profile or os.environ.get("MECH_LLM_PROFILE") or llm.config()["default_profile"]
    stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
    entries = []
    for family in families:
        print(f"\n{family}")
        for v, params in enumerate(VARIANTS[family]):
            shape = s2.BUILDERS[family](**params)
            step = s2.export(shape, OUT / "parts" / f"{family}_{v}.step")
            volume = shape.val().Volume()
            for i in range(a.n):
                entries.append(run_scored(family, step, volume, a, f"{family}_v{v}_r{i}_{stamp}",
                                          12345 + 10 * i))
                save(entries, f"score_{profile}_{stamp}.json")      # kept up to date as runs finish
    summarize(entries)
    print(ledger.summary(run_id="step5"))
    print("(ledger table covers every step5 run so far)")
    print("wrote", OUT / f"score_{profile}_{stamp}.json")


def cmd_bores(a):
    t = describe_faces(a.step)
    if not t["ok"]:
        raise SystemExit(t["error"])
    for f in (f for f in t["faces"] if f["type"] == "Cylinder"):
        print(f"face {f['face']:3d}  radius {f.get('radius_mm')}  axis {f.get('axis')}  "
              f"axis point {f.get('axis_point')}  extent {f['extent_mm']}")
    merged, members = merge_bores(t["faces"])
    print(f"{len(t['faces'])} faces -> {len(merged)} entries; joined bores: {members or 'none'}")


def cmd_part(a):
    step = pathlib.Path(a.step)
    volume = cq.importers.importStep(str(step)).val().Volume()
    stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
    entry = run_scored(a.family, step, volume, a, f"{a.family}_{step.stem}_{stamp}", 12345)
    print(json.dumps(entry, indent=2))


# ---------------- offline ----------------
def F(face, kind, center, extent, area=100.0):
    return {"face": face, "type": kind, "area_mm2": area, "center_mm": center, "extent_mm": extent}


# a hand-made wall bracket table: faces 1-4 bolt holes, 5 pin hole, 6 back face
FACES = [F(1, "Cylinder", [3, -20, -12], [6, 6.5, 6.5]), F(2, "Cylinder", [3, -20, -58], [6, 6.5, 6.5]),
         F(3, "Cylinder", [3, 20, -12], [6, 6.5, 6.5]), F(4, "Cylinder", [3, 20, -58], [6, 6.5, 6.5]),
         F(5, "Cylinder", [90, 0, -12], [10, 12, 10]), F(6, "Plane", [0, 0, -35], [0, 60, 70])]


def answer(support=(1, 2, 3, 4), load=(5,), missing=(), s_type="Cylinder", s_d=6.5, l_d=10):
    return json.dumps({"support": {"faces": list(support), "face_type": s_type, "diameter_mm": s_d},
                       "load": {"faces": list(load), "face_type": "Cylinder", "diameter_mm": l_d},
                       "missing": list(missing), "note": "test"})


def good_sim(*args, **kw):
    return {"status": "success", "stage": "results", "error": None, "solver_status": "finished",
            "inputs": {"support_faces": args[2], "load_faces": args[3]}, "mesh": {"n_tets": 1},
            "warnings": [], "metrics": {"mass_t": 0.0002, "max_disp_mm": 0.05, "safety_factor": 3.0}}


def bad_sim(stage, error):
    def f(*args, **kw):
        return {"status": "failed", "stage": stage, "error": error, "solver_status": "not_run",
                "inputs": {"support_faces": args[2], "load_faces": args[3]}, "warnings": [], "metrics": {}}
    return f


def offline(_):
    os.environ["MECH_LLM_LEDGER"] = tempfile.mkdtemp() + "/ledger.jsonl"
    os.environ.pop("MECH_LLM_PROFILE", None)
    queue, seen = [], []

    def fake(s, messages, temperature, seed, schema):
        seen.append([dict(m) for m in messages])
        return llm.Reply(queue.pop(0), s["backend"], s["model"], 100, 50, 0, 0, "stop")
    real = llm._send_anthropic, llm._send_openai
    llm._send_anthropic = llm._send_openai = fake

    job = job_for("wall_bracket", design_id="offline1", seed=1)

    def run(replies, sims=(good_sim,), faces=FACES, **kw):
        queue[:] = replies
        seen.clear()
        calls = []

        def simulate(*args, **kwargs):
            calls.append((args, kwargs))
            return sims[min(len(calls), len(sims)) - 1](*args, **kwargs)
        out = run_setup(job, "part.step", 70000.0, workdir=tempfile.mkdtemp(), simulate=simulate,
                        list_faces=lambda _: {"ok": True, "faces": faces}, **kw)
        return out, calls

    print("code check")
    def problems(text):
        return check_choice(SetupChoice.model_validate_json(text), FACES)
    check("right answer passes", not problems(answer()), problems(answer()))
    check("unknown face", problems(answer(load=(99,))))
    check("wrong face type", problems(answer(support=(1, 2, 3, 6))))
    check("wrong diameter", problems(answer(load=(1,), support=(2, 3, 4))))
    check("face in both groups", problems(answer(load=(1,), l_d=6.5)))
    check("empty group", problems(answer(load=())))
    check("duplicate face", problems(answer(support=(1, 1, 2, 3, 4))))
    check("cylinder without diameter", problems(answer(s_d=None)))
    check("missed bolt hole is spotted",
          unpicked_twins(SetupChoice.model_validate_json(answer(support=(1, 2, 3))), FACES) == [4])
    check("a complete answer raises no look-alike query",
          not unpicked_twins(SetupChoice.model_validate_json(answer()), FACES))

    print("prompt")
    prompt = SYSTEM + user_prompt(job, FACES)
    check("prompt has the interfaces, load and every face",
          job.requirements.interfaces in prompt and "-800" in prompt
          and all(f"face {n}:" in prompt for n in range(1, 7)))

    print("loop")
    out, calls = run([answer()])
    check("good answer solves in one call", out["status"] == "success" and len(calls) == 1, out)
    a, kw = calls[0]
    check("force, material and fidelity come from the job",
          a[4] == job.requirements.load and a[5] == job.requirements.material
          and kw["fidelity"] == job.fidelity and kw["support_dofs"] == (1, 2, 3), (a, kw))
    design = {"status": "success", "script_path": "runs/x/attempt1.py", "attempts": [{"step_sha": "a"}]}
    r = result_from_records(job, design, out["sim"])
    check("success joins into a result record", r.status == "success" and r.support_faces == [1, 2, 3, 4], r)

    out, _ = run(["no json here", answer(load=(99,)), answer()])
    check("unreadable then rejected then right", out["status"] == "success"
          and [r["outcome"] for r in out["attempts"]] == ["unreadable", "rejected", "solved"], out["attempts"])
    check("rejection reason is fed back", "99" in seen[-1][-1]["content"], seen[-1][-1])

    out, calls = run(["x", "x", "x"])
    r = result_from_records(job, design, out["sim"])
    check("three bad answers give a structured failure", out["reason"] == "invalid_choice"
          and not calls and (r.status, r.stage) == ("failed", "setup"), out)

    out, _ = run([answer(support=(1, 2, 3)), answer()])
    check("missed hole is queried, then fixed", out["choice"]["support_faces"] == [1, 2, 3, 4]
          and out["attempts"][0]["outcome"] == "queried", out)
    out, _ = run([answer(support=(1, 2, 3))] * 2)
    check("a repeated answer to the query is accepted, with a warning",
          out["status"] == "success" and out["sim"]["warnings"], out)

    out, calls = run([answer(load=(), missing=["pin hole"])] * 2)
    check("missing interface is double-checked, then reported", out["reason"] == "interface_missing"
          and len(out["attempts"]) == 2 and not calls, out)

    moved = bad_sim("inp", "60% of the load area touches the supports")
    out, calls = run([answer(support=(1, 2), load=(3,), l_d=6.5), answer()])
    check("twin query comes before the solve", out["attempts"][0]["outcome"] == "queried" and len(calls) == 1,
          out["attempts"])
    out, calls = run([answer(), answer(support=(1, 2, 3, 4), load=(5,))], sims=(moved, good_sim))
    check("repeating a failed choice stops without solving again",
          out["reason"] == "repeated_choice" and len(calls) == 1 and out["stage"] == "inp", out)
    out, calls = run([answer(support=(6,), s_type="Plane", s_d=None), answer()], sims=(moved, good_sim))
    check("solve failure is repaired by a new choice", out["status"] == "success" and len(calls) == 2
          and "60%" in seen[-1][-1]["content"], out)
    out, calls = run([answer()], sims=(bad_sim("mesh", "3 inverted elements"),))
    check("mesh failure goes straight back, no retry", out["reason"] == "simulation"
          and out["stage"] == "mesh" and len(out["attempts"]) == 1, out)
    out, calls = run([answer()], sims=(bad_sim("solve", "timeout after 300s"),))
    check("solver timeout is not retried", len(out["attempts"]) == 1, out)

    out, calls = run([answer(support=(1, 2, 3))], max_attempts=1)
    check("max_attempts=1 gives no feedback at all", out["status"] == "success" and len(seen) == 1, out)
    out, calls = run([answer()], solve=False)
    check("--no-solve stops after the code check", out["status"] == "success" and not calls
          and out["sim"] is None, out)
    out, _ = run([])
    check("a failed model call is a structured failure", out["reason"] == "llm_error", out)
    print("further doubts")
    def pick(sup, load, s_d=6.5, l_d=10):
        return SetupChoice.model_validate_json(answer(support=sup, load=load, s_d=s_d, l_d=l_d))
    HOLES = [F(1, "Cylinder", [0, 0, 0], [6.5, 6.5, 10]), F(2, "Cylinder", [40, 0, 0], [6.5, 6.5, 10]),
             F(3, "Cylinder", [0, 40, 0], [6.5, 6.5, 10]), F(4, "Cylinder", [40, 40, 0], [6.5, 6.5, 10]),
             F(5, "Cylinder", [20, 20, 30], [10, 12, 10])]
    half = [F(1, "Cylinder", [0, 0, 0], [6.5, 6.5, 10]), F(2, "Cylinder", [0.6, 0.6, 0], [6.5, 3.3, 10]),
            F(3, "Cylinder", [40, 0, 0], [6.5, 6.5, 10])]
    check("the other half of a split bore is spotted", unpicked_pieces(pick((1,), (3,), l_d=6.5), half) == [2])
    check("no piece is reported when every face is picked", not unpicked_pieces(pick((1, 2), (3,), l_d=6.5), half))
    check("a regular pattern raises no doubt", find_doubts(pick((1, 2, 3, 4), (5,)), HOLES) == {})
    far = HOLES + [F(6, "Cylinder", [300, 0, 0], [6.5, 6.5, 10])]
    check("a support far from the others is spotted", far_supports(pick((1, 2, 3, 4, 6), (5,)), far) == [6])
    check("two supports are too few to judge", not far_supports(pick((1, 2), (5,)), far))
    split = HOLES[:3] + [F(7, "Cylinder", [0.6, 0.6, 0], [6.5, 3.3, 10]), HOLES[4]]
    check("the two halves of one bore count as one support hole",
          not far_supports(pick((1, 7, 2, 3), (5,)), split), far_supports(pick((1, 7, 2, 3), (5,)), split))
    check("flat supports are not judged by spacing",
          not far_supports(SetupChoice.model_validate_json(answer(support=(6,), s_type="Plane", s_d=None)), FACES))
    long_t = [F(1, "Cylinder", [50, 0, 0], [100, 6.5, 6.5]), HOLES[4]]
    check("a hole running through the whole part is spotted", long_bores(pick((1,), (5,)), long_t) == [1])
    check("holes in a flange are not", not long_bores(pick((1, 2, 3, 4), (5,)), HOLES))
    check("the query names every concern",
          all(t in doubt_message({"unpicked": [2], "long": [1], "far": [6]})
              for t in ("Faces [2]", "Faces [1]", "Support faces [6]", "repeat it")))
    LONGF = [F(n, "Cylinder", [50, y, z], [100, 6.5, 6.5]) for n, (y, z) in
             zip((1, 2, 3, 4), ((-20, -12), (-20, -58), (20, -12), (20, -58)))] + FACES[4:]
    out, calls = run([answer(), answer()], faces=LONGF)
    check("a long-bore doubt is queried once, and a repeated answer is accepted with a warning",
          out["status"] == "success" and [r["outcome"] for r in out["attempts"]] == ["queried", "solved"]
          and "much longer" in seen[-1][-1]["content"]
          and any("longer than their diameter" in w for w in out["sim"]["warnings"]), out)
    out, calls = run([answer()], faces=LONGF, max_attempts=1)
    check("max_attempts=1 asks nothing but still warns", out["status"] == "success" and len(seen) == 1
          and out["sim"]["warnings"], out)
    print("split bores are one entry")
    def piece(n, bbox, center, extent, axis=(0, 1, 0), point=(90, 0, -12), r=5.0, area=80.0):
        f = F(n, "Cylinder", list(center), list(extent), area)
        return {**f, "axis": list(axis), "axis_point": list(point), "radius_mm": r, "bbox_mm": list(bbox)}
    lower = piece(5, (85, -6, -17, 95, 6, -12), (90, 0, -14.1), (10, 12, 5))
    upper = piece(7, (85, -6, -12, 95, 6, -7), (90, 0, -9.9), (10, 12, 5))
    merged, members = merge_bores([lower, upper])
    check("two halves with the same axis and radius become one entry",
          len(merged) == 1 and members == {5: [5, 7]}, merged)
    m = merged[0]
    check("the entry has the summed area, the whole bounding box and its pieces",
          m["face"] == 5 and m["area_mm2"] == 160.0 and m["extent_mm"] == [10.0, 12.0, 10.0]
          and m["pieces"] == [5, 7], m)
    check("its centre is the area-weighted mean", abs(m["center_mm"][2] + 12.0) < 0.05, m["center_mm"])
    far_end = (85, -6, -12, 95, 6, -7)
    check("a different radius is not joined",
          len(merge_bores([lower, piece(8, far_end, (90, 0, -9.9), (10, 12, 5), r=3.0)])[0]) == 2)
    check("a parallel axis that is offset is not joined",
          len(merge_bores([lower, piece(9, far_end, (90, 0, -9.9), (10, 12, 5), point=(90, 0, -20))])[0]) == 2)
    check("a crossing axis is not joined",
          len(merge_bores([lower, piece(10, far_end, (90, 0, -9.9), (10, 12, 5), axis=(1, 0, 0))])[0]) == 2)
    check("the direction of the axis does not matter",
          same_bore(lower, piece(12, far_end, (90, 0, -9.9), (10, 12, 5), axis=(0, -1, 0))))
    chained = merge_bores([lower, piece(11, (85, 6, -17, 95, 18, -7), (90, 12, -12), (10, 12, 10))])
    check("pieces end to end on one axis are joined, and their lengths add up",
          len(chained[0]) == 1 and chained[0][0]["extent_mm"] == [10.0, 24.0, 10.0], chained[0])
    check("faces without axis data are never joined", len(merge_bores(FACES[:4])[0]) == 4 and not merge_bores(FACES)[1])
    check("a face number inside a joined bore stands for the whole bore",
          expand([5], members) == [5, 7] and expand([1], members) == [1] and representatives(members) == {5: 5, 7: 5})
    check("the table says the entry is one hole and hides the other piece",
          "CAD faces 5+7" in face_table(merged) and "face 7:" not in face_table(merged), face_table(merged))
    SPLIT = FACES[:4] + [lower, F(6, "Plane", [0, 0, -35], [0, 60, 70]), upper]
    out, calls = run([answer(load=(5,))], faces=SPLIT)
    check("choosing the entry loads both pieces",
          out["status"] == "success" and calls[0][0][3] == [5, 7] and out["choice"]["load_faces"] == [5, 7], out)
    check("the agent never sees the second piece", "CAD faces 5+7" in seen[0][1]["content"]
          and "face 7:" not in seen[0][1]["content"], seen[0][1]["content"])
    out, calls = run([answer(load=(5, 7))], faces=SPLIT)
    check("naming both pieces is not a duplicate",
          out["status"] == "success" and calls[0][0][3] == [5, 7] and out["attempts"][0]["agent_said"]["load"] == [5, 7], out)
    out, calls = run([answer(load=(7,))], faces=SPLIT)
    check("naming only the hidden piece still chooses the bore", out["status"] == "success"
          and calls[0][0][3] == [5, 7], out)
    check("setup calls are in the ledger under the design",
          any(r["role"] == "setup" and r["design_id"] == "offline1" for r in ledger.rows()))
    llm._send_anthropic, llm._send_openai = real

    print("scoring")
    s = score_choice("wall_bracket", FACES, {"support_faces": [1, 2, 3, 4], "load_faces": [5]})
    check("key choice scores exact", s["both_exact"] is True, s)
    s = score_choice("wall_bracket", FACES, {"support_faces": [6], "load_faces": [5]})
    check("wall face as support scores wrong", s["support"]["exact"] is False and s["load"]["exact"], s)
    s = score_choice("wall_bracket", FACES[:4], None)
    check("part without a pin hole is marked, not scored", s["interface_absent"] and s["both_exact"] is None, s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("offline").set_defaults(fn=offline)
    p = sub.add_parser("show"); p.add_argument("family", choices=list(VARIANTS)); p.set_defaults(fn=cmd_show)
    p = sub.add_parser("score"); p.add_argument("family", nargs="*"); p.add_argument("-n", type=int, default=3)
    p.set_defaults(fn=cmd_score)
    b = sub.add_parser("bores"); b.add_argument("step"); b.set_defaults(fn=cmd_bores)
    q = sub.add_parser("part"); q.add_argument("family", choices=list(VARIANTS)); q.add_argument("step")
    q.set_defaults(fn=cmd_part)
    for s in (p, q):
        s.add_argument("--profile")
        s.add_argument("--no-solve", action="store_true")
        s.add_argument("--no-schema", action="store_true", help="do not request structured output")
        s.add_argument("--max-attempts", type=int, default=3)
    args = ap.parse_args()
    args.fn(args)
    if args.cmd == "offline":
        print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    sys.exit(0 if all(RESULTS) else 1)
