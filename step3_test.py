"""Step 3 checks. Run from the repo root.

  python step3_test.py offline                 no models, no network: schemas, switching, ledger math
  python step3_test.py ping ROLE [--profile P] one real call; checks the ledger row
  python step3_test.py brief CASE [--profile P] real intake call with structured output
  python step3_test.py design CASE [--profile P] real Builder run from a job spec; shows its cost
  python step3_test.py ledger [--run ID]       cost table
"""
import argparse, json, os, sys, tempfile

import ledger, llm
from schemas import (Brief, BriefFields, JobSpec, PlanItem, result_from_records)
import step2_test as s2

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"   {detail}"))


def tagged_brief(case):
    """The hidden spec of a Step 2 case, tagged the way that case expects."""
    s2.need_levels()
    missing = s2.assumed_fields(case)
    spec = s2.hidden_spec(case)
    spec["interfaces"] = "; ".join(spec["interfaces"].values())    # the brief holds it as text
    return {k: {"value": v, "source": "assumed" if k in missing else "stated"}
            for k, v in spec.items()}


def make_job(case, **settings):
    brief = Brief(**tagged_brief(case), request=s2.render(case), frame=s2.FAM[case["family"]]["frame"])
    item = PlanItem(intent="a simple ribbed one-piece part", prompt="Keep the geometry simple.",
                    param_ranges=[{"name": "wall_t", "min": 4, "max": 10}], parent_ids=[])
    return brief, item, JobSpec.from_plan(brief, item, round=1, **settings)


def offline(_):
    os.environ["MECH_LLM_LEDGER"] = tempfile.mkdtemp() + "/ledger.jsonl"
    os.environ.pop("MECH_LLM_PROFILE", None)

    print("briefs")
    bad = {}
    for cid, case in s2.CASES.items():
        try:
            dumped = BriefFields(**tagged_brief(case)).model_dump()
            failures, _ = s2.check_brief(case, dumped)
            if failures:
                bad[cid] = failures
        except Exception as e:
            bad[cid] = str(e)
    check(f"all {len(s2.CASES)} cases validate and pass step2 check_brief", not bad, bad)

    case = s2.CASES["wall_bracket.full.tight"]
    def broken(field, value=None, source="stated", drop=False):
        d = tagged_brief(case)
        if drop:
            del d[field]
        else:
            d[field] = {"value": value, "source": source}
        try:
            BriefFields(**d)
            return False
        except ValueError:
            return True
    good = tagged_brief(case)
    check("rejects envelope with min >= max", broken("envelope", {"x": [5, 5], "y": [0, 1], "z": [0, 1]}))
    check("rejects zero load", broken("load", [0, 0, 0]))
    check("rejects load with two components", broken("load", [1, 0]))
    check("rejects unknown material", broken("material", "unobtainium"))
    check("rejects weights that sum to 0.8", broken("priorities", {"mass": 0.5, "stiffness": 0.3}))
    check("rejects negative mass limit", broken("max_mass_g", -1))
    check("rejects unknown source tag", broken("max_mass_g", 100, "guessed"))
    check("rejects missing field", broken("max_mass_g", drop=True))

    print("job spec")
    brief, item, job = make_job(case)
    check("requirements equal brief values",
          all(job.model_dump()["requirements"][k] == good[k]["value"] for k in good))
    try:
        PlanItem(**item.model_dump(), max_mass_g=9999)
        check("planner output cannot carry a requirement", False)
    except ValueError:
        check("planner output cannot carry a requirement", True)
    check("survives a JSON round trip", JobSpec.model_validate_json(job.model_dump_json()) == job)
    text = job.builder_prompt()
    check("builder prompt has the limits",
          f"{job.requirements.max_mass_g:g} g" in text and f"{job.requirements.max_disp_mm:g} mm" in text, text)

    print("switching and ledger (backends faked)")
    def fake(s, messages, temperature, seed, schema):
        return llm.Reply("ok", s["backend"], s["model"], 1000, 500, 0, 0, "stop")
    real = llm._send_anthropic, llm._send_openai
    llm._send_anthropic = llm._send_openai = fake
    msg = [{"role": "user", "content": "hi"}]
    want = {"hybrid": ("anthropic", "ollama"), "all_cloud": ("anthropic", "anthropic"),
            "all_local": ("ollama", "ollama")}
    for profile, (planner, builder) in want.items():
        with ledger.tags(run_id=profile):
            got = (llm.complete("planner", msg, profile=profile).backend,
                   llm.complete("builder", msg, profile=profile).backend)
        check(f"{profile}: planner, builder on {planner}, {builder}", got == (planner, builder), got)
    os.environ["MECH_LLM_PROFILE"] = "all_local"
    check("environment variable switches placement", llm.complete("judge", msg).backend == "ollama")
    del os.environ["MECH_LLM_PROFILE"]
    with ledger.tags(run_id="price", design_id="d1", round=1):
        h, sn = llm.complete("planner", msg), llm.complete("judge", msg)
        loc = llm.complete("builder", msg)
        ledger.record_tool("solve", 2.0, cores=4)
    check("Haiku 1000 in + 500 out = $0.00035", abs(h.usd - 0.00035) < 1e-12, h.usd)
    check("Sonnet 1000 in + 500 out = $0.007", abs(sn.usd - 0.007) < 1e-12, sn.usd)
    check("local call costs $0", loc.usd == 0)
    check("Haiku prompt over 100K pays 5x",
          abs(llm.price("claude-haiku-5-5", 200000, 0) - 0.10) < 1e-12)
    t = ledger.totals(design_id="d1")
    check("totals: 3000 cloud, 1500 local tokens, 8 CPU core-s, $0.00735",
          (t["cloud_tokens"], t["local_tokens"], t["cpu_core_s"]) == (3000, 1500, 8.0)
          and abs(t["usd"] - 0.00735) < 1e-9 and t["gpu_s"] >= 0, t)
    check("every row has run, role, time",
          all(r["run_id"] and r["role"] and r["seconds"] >= 0 for r in ledger.rows()))

    def boom(*a):
        raise ConnectionError("no server")
    llm._send_openai = boom
    try:
        llm.complete("builder", msg)
    except ConnectionError:
        pass
    last = ledger.rows()[-1]
    check("failed call is logged", last["ok"] is False and "no server" in last["error"], last)
    llm._send_anthropic, llm._send_openai = real

    print("result record")
    design = {"status": "success", "script_path": "runs/x/attempt1.py",
              "attempts": [{"step_sha": "abc", "error": None}]}
    sim = {"status": "success", "stage": "results", "inputs": {"support_faces": [1], "load_faces": [2]},
           "mesh": {"n_tets": 10}, "solver_status": "finished", "warnings": [],
           "metrics": {"mass_t": 0.000190, "max_disp_mm": 0.08, "stiffness_n_per_mm": 1e4,
                       "peak_stress_mpa": 50.0, "stress_p99_mpa": 40.0, "safety_factor": 5.5,
                       "equilibrium_residual": 1e-12}}
    r = result_from_records(job, design, sim, cost=t)
    check("success record, 0.000190 t = 190 g",
          r.status == "success" and abs(r.metrics.mass_g - 190) < 1e-9 and r.step_path.endswith("attempt1.step"), r)
    r = result_from_records(job, {"status": "failed", "attempts": [{"error": "SyntaxError: x"}]})
    check("failed design gives a structured failure",
          (r.status, r.stage) == ("failed", "design") and "SyntaxError" in r.error, r)
    return report()


def report():
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    return 0 if all(RESULTS) else 1


def ping(a):
    with ledger.tags(run_id="step3-ping"):
        r = llm.complete(a.role, [{"role": "user", "content": "Reply with the single word: ready"}],
                         profile=a.profile)
    row = ledger.rows(run_id="step3-ping")[-1]
    print(json.dumps(row, indent=2), "\nreply:", repr(r.text[-200:]))
    check("reply says ready", "ready" in r.text.lower(), r.text)
    check("tokens and time logged", row["input_tokens"] > 0 and row["output_tokens"] > 0 and row["seconds"] > 0, row)
    if row["placement"] == "cloud":
        check("cloud call has a dollar cost and no GPU time", row["usd"] > 0 and row["gpu_s"] == 0, row)
    else:
        check("local call has GPU time and no dollar cost", row["gpu_s"] > 0 and row["usd"] == 0, row)
    return report()


def brief_cmd(a):
    case = s2.CASES[a.case]
    s2.need_levels()
    user = s2.FAM[case["family"]]["frame"] + "\n\n" + s2.render(case)
    with ledger.tags(run_id="step3-brief"):
        r = llm.complete("intake", [{"role": "system", "content": s2.PARAM_SYSTEM},
                                    {"role": "user", "content": user}],
                         profile=a.profile, schema=BriefFields, temperature=0.4, seed=12345)
    print(r.text)
    try:
        b = BriefFields(**r.json())
    except ValueError as e:
        check("reply validates against BriefFields", False, f"{e} (finish_reason {r.finish_reason})")
        return report()
    check("reply validates against BriefFields", True)
    failures, compare = s2.check_brief(case, b.model_dump())
    print(json.dumps({"vs_hidden": compare}, indent=2))
    check("tags and stated values as Step 2 expects", not failures, failures)
    print(ledger.summary(run_id="step3-brief"))
    return report()


def design_cmd(a):
    from repair_loop import run_design
    _, _, job = make_job(s2.CASES[a.case], seed=12345)
    with ledger.tags(run_id="step3-design", round=job.round):
        rec = run_design(job.builder_prompt(), max_attempts=job.attempt_budget, seed=job.seed,
                         design_id=job.design_id, profile=a.profile)
    cost = ledger.totals(design_id=job.design_id)
    result = result_from_records(job, rec, cost=cost)    # simulation is joined in step 6
    print(result.model_dump_json(indent=2))
    print(ledger.summary(design_id=job.design_id))
    check("design cost has tokens and CPU time",
          cost["cloud_tokens"] + cost["local_tokens"] > 0 and cost["cpu_core_s"] > 0, cost)
    return report()


def ledger_cmd(a):
    print(ledger.summary(**({"run_id": a.run} if a.run else {})))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("offline").set_defaults(fn=offline)
    roles = list(llm.config()["profiles"]["hybrid"])
    profiles = list(llm.config()["profiles"])
    p = sub.add_parser("ping"); p.add_argument("role", choices=roles); p.set_defaults(fn=ping)
    q = sub.add_parser("brief"); q.add_argument("case", choices=list(s2.CASES)); q.set_defaults(fn=brief_cmd)
    d = sub.add_parser("design"); d.add_argument("case", choices=list(s2.CASES)); d.set_defaults(fn=design_cmd)
    for x in (p, q, d):
        x.add_argument("--profile", choices=profiles)
    l = sub.add_parser("ledger"); l.add_argument("--run"); l.set_defaults(fn=ledger_cmd)
    args = ap.parse_args()
    sys.exit(args.fn(args))
