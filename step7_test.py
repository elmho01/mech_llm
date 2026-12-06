"""Step 7 checks. Run from the repo root.

  python step7_test.py offline                 real CAD, face lister, mesher, solver and AuCaM; faked model:
                                               stage records, equivalence with run_job, campaigns, controller modes
  python step7_test.py run CASE [CASE ...]     real models: one execution campaign over the cases (-n repeats)
  python step7_test.py run --all               every case in briefs.json

run takes --mode static|rules, --profile P, --table PATH, --parallel-design N, --parallel-setup N,
--parallel-solve N, --workdir DIR. It prints one line per design, then the ledger by role, and writes
runs/step7/run_<stamp>.json.
offline needs gmsh, ccx and aucam installed, like the rest of the pipeline. Only the language model is faked.
"""
import argparse, asyncio, collections, datetime, json, logging, math, os, pathlib, sys, tempfile, threading

import ledger, llm
import step2_test as s2
import visualize
from aucam import CampaignManager
from exec_campaign import CancelBoard, StageController, load_table, run_campaign, run_campaign_sync
from mesh_tool import MAX_NODES
from pipeline import run_job
from schemas import ResultRecord
from setup_agent import run_setup
from stage_schemas import RunSettings
from stages import cache_path, design_stage, setup_stage, solve_stage
from step3_test import make_job
from step6_test import NO_HOLES, SCRIPT, reply_for, setup_answer

OUT = pathlib.Path("runs/step7")
RESULTS = []
CASE = s2.CASES["wall_bracket.full.tight"]
logging.getLogger("aucam").setLevel(logging.CRITICAL)      # expected failures would print tracebacks


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"   {detail}"))


def report():
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    return 0 if all(RESULTS) else 1


# ---------------- run: real models ----------------
def cmd_run(a):
    cases = list(s2.CASES) if a.all else a.case
    if not cases:
        raise SystemExit("name at least one case, or use --all")
    s2.need_levels()
    table = load_table(a.table)
    if a.profile:
        table["settings"]["profile"] = a.profile
    for stage in ("design", "setup", "solve"):
        n = getattr(a, f"parallel_{stage}")
        if n:
            table["parallel"][stage] = n
    jobs, names = [], {}
    for cid in cases:
        for i in range(a.n):
            _, _, job = make_job(s2.CASES[cid], seed=12345 + 10 * i)
            jobs.append(job)
            names[job.design_id] = cid
    stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
    name = f"step7_{stamp}"
    t0 = datetime.datetime.now()
    run = run_campaign_sync(jobs, mode=a.mode, workdir=a.workdir or OUT / "jobs", table=table, name=name,
                            summary_path=str(OUT / f"{name}_summary.txt"))
    secs = (datetime.datetime.now() - t0).total_seconds()
    rows = []
    for job in jobs:
        r, st = run.results[job.design_id], run.stages[job.design_id]
        print(f"  {names[job.design_id]:36s} {job.design_id}  {r.status:9s} stage {r.stage:9s} reason {str(r.reason):22s} "
              f"designs {r.job_attempts}  launches {[(s.stage, s.status) for s in st]}\n      seconds {r.seconds}")
        if r.status == "success":
            m = r.metrics
            print(f"      {m.mass_g:.1f} g, {m.max_disp_mm:.4f} mm, SF {m.safety_factor:.2f}; support {r.support_faces} load {r.load_faces}")
        elif r.error:
            print(f"      {r.error[:300]}")
        rows.append({"case": names[job.design_id], **r.model_dump(), "stages": [s.model_dump() for s in st]})
    print(f"\ncampaign {name}: {run.outcome.exit_reason}, completed {run.outcome.completed}, failed {run.outcome.failed}, "
          f"{secs:.0f} s, spent {run.outcome.spent}")
    print(ledger.summary(run_id=name))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"run_{stamp}.json").write_text(json.dumps({"mode": a.mode, "table": table, "seconds": secs,
                                                       "decisions": run.decisions, "designs": rows}, indent=1))
    check("every design has a valid result record",
          all(ResultRecord.model_validate_json(r.model_dump_json()) == r for r in run.results.values()))
    check("every failure has a stage, reason and error",
          all(r.reason and r.error for r in run.results.values() if r.status == "failed"))
    print("wrote", OUT / f"run_{stamp}.json")
    return report()


# ---------------- offline ----------------
def varied(n):
    return f'import cadquery as cq\nresult = cq.Workplane("XY").box(60, 30, {10 + n})\n'


class Fake:
    """A fake model, answering by what the prompt says so that parallel designs do not need a queue.
    The job's intent picks the behaviour:
      (anything else)    the valid part with two holes, and the setup agent picks the right faces
      [no-holes]         a part with no holes at first, the valid part once the prompt carries a retry
      [always-no-holes]  a different part with no holes every time
      [same-no-holes]    the same part with no holes every time"""

    def __init__(self):
        self.calls = collections.Counter()
        self.seen = []
        self.n = 0
        self.lock = threading.Lock()

    def __call__(self, s, messages, temperature, seed, schema):
        role, text = s["role"], messages[1]["content"]
        with self.lock:
            self.calls[role] += 1
            self.seen.append((role, [dict(m) for m in messages], temperature))
            if "[always-no-holes]" in text:
                self.n += 1
            n = self.n
        if role == "setup":
            reply = setup_answer(text)
        elif "[always-no-holes]" in text:
            reply = reply_for(varied(n))
        elif "[same-no-holes]" in text or ("[no-holes]" in text and "previous design" not in text):
            reply = reply_for(NO_HOLES)
        else:
            reply = reply_for(SCRIPT)
        return llm.Reply(reply, s["backend"], s["model"], 100, 50, 0, 0, "stop")

    def builder_prompts(self):
        return [m[1]["content"] for role, m, _ in self.seen if role == "builder"]

    def setup_prompts(self):
        return [m[1]["content"] for role, m, _ in self.seen if role == "setup"]


def mk(tag, intent=None, **kw):
    _, _, job = make_job(CASE, design_id=tag, seed=1, **kw)
    return job if intent is None else job.model_copy(update={"intent": intent})


def max_overlap(recs):
    events = sorted([(r.started_at, 1) for r in recs] + [(r.ended_at, -1) for r in recs])
    cur = best = 0
    for _, d in events:
        cur += d
        best = max(best, cur)
    return best


def close(x, y):
    return (x is None and y is None) or (x is not None and y is not None
                                         and math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-12))


def same_result(a, b):
    keys = ("status", "stage", "reason", "attempts", "job_attempts", "support_faces", "load_faces",
            "solver_status", "warnings")
    ma, mb = a.metrics.model_dump(), b.metrics.model_dump()
    return (all(getattr(a, k) == getattr(b, k) for k in keys) and ma.keys() == mb.keys()
            and all(close(ma[k], mb[k]) for k in ma) and (a.mesh or {}).get("n_nodes") == (b.mesh or {}).get("n_nodes"))


def of(run, design_id, stage, nth=1):
    """The nth StageRecord of a stage for a design."""
    return [r for r in run.stages[design_id] if r.stage == stage][nth - 1]


def offline(_):
    os.environ["MECH_LLM_LEDGER"] = tempfile.mkdtemp() + "/ledger.jsonl"
    os.environ.pop("MECH_LLM_PROFILE", None)
    os.environ.pop("MECH_LLM_VIEWS", None)
    work = pathlib.Path(tempfile.mkdtemp())
    fake = Fake()
    real = llm._send_anthropic, llm._send_openai
    real_render = visualize.render_record
    llm._send_anthropic = llm._send_openai = fake

    def go(jobs, mode="rules", name=None, table=None, settings=None, fns=None, board=None, cm=None):
        t = load_table()
        t.update(table or {})
        t["settings"].update({"view": False, **(settings or {})})
        return run_campaign_sync(jobs, mode=mode, workdir=tempfile.mkdtemp(dir=work), table=t, name=name,
                                 policy_interval_s=0.2, idle_exit_s=60, fns=fns, board=board, cm=cm)

    def kinds(run):
        return [d["action"]["kind"] for d in run.decisions]
    try:
        print("table, settings and modes")
        t = load_table()
        check("the value table loads and its settings validate", RunSettings.model_validate(t["settings"]).design_attempts == 1)
        try:
            load_table({**t, "claims": {"design": {}, "setup": {}}})
            check("a value table without a stage entry is rejected", False)
        except ValueError:
            check("a value table without a stage entry is rejected", True)
        try:
            RunSettings(bogus=1)
            check("an unknown run setting is rejected", False)
        except ValueError:
            check("an unknown run setting is rejected", True)
        for bad, err in (("llm", NotImplementedError), ("mixed", NotImplementedError), ("fast", ValueError)):
            try:
                StageController([mk("m1")], mode=bad, workdir=work / "m")
                check(f"mode {bad!r} is refused", False)
            except err:
                check(f"mode {bad!r} is refused", True)
        try:
            StageController([mk("dup"), mk("dup")], workdir=work / "m")
            check("two jobs with one design_id are refused", False)
        except ValueError:
            check("two jobs with one design_id are refused", True)

        print("equivalence with run_job: the same job through the three stages, static mode, same settings")
        job = mk("eqv_job")
        base = run_job(job, workdir=work / "base", job_attempts=1, setup_attempts=3, view=False)
        job_b = job.model_copy(update={"design_id": "eqv_stage"})
        run = go([job_b], mode="static", name="eqv",
                 settings={"design_attempts": job.attempt_budget, "setup_attempts": 3, "fidelity": job.fidelity,
                           "max_nodes": MAX_NODES})
        r = run.results["eqv_stage"]
        check("run_job succeeded on the baseline", base.status == "success", base)
        check("the stages give the same result record (metrics, faces, mesh, warnings)", same_result(base, r), (base, r))
        check("the stage seconds are filled in", set(r.seconds) == {"design", "setup", "simulate", "total"}
              and r.seconds["design"] > 0 and r.seconds["simulate"] > 0, r.seconds)
        check("model tokens match run_job's", r.cost.local_tokens == base.cost.local_tokens, (r.cost, base.cost))
        check("the campaign ended on its goal and no workflow failed", run.outcome.goal_reached
              and sum(run.outcome.failed.values()) == 0, (run.outcome.exit_reason, run.outcome.failed))
        check("result.json is written like run_job's",
              ResultRecord.model_validate_json((run.controller.workdir / "eqv_stage" / "result.json").read_text()) == r)

        print("stage records (default settings: one setup answer)")
        run = go([mk("rec_job")], mode="static", name="recs")
        d_rec, p_rec, s_rec = run.stages["rec_job"]
        check("three records, design, setup, solve, all successful",
              [(x.stage, x.status) for x in (d_rec, p_rec, s_rec)] == [("design", "success"), ("setup", "success"),
                                                                       ("solve", "success")],
              [(x.stage, x.status) for x in run.stages["rec_job"]])
        check("design: tokens and call count of this launch alone",
              d_rec.tokens == {"prompt": 100, "completion": 50} and d_rec.llm_calls == 1 and d_rec.spend.local_tokens == 150, d_rec)
        check("setup: one model call, 150 tokens",
              p_rec.tokens == {"prompt": 100, "completion": 50} and p_rec.llm_calls == 1 and p_rec.spend.local_tokens == 150, p_rec)
        check("solve: no model call, CPU time is the solve", s_rec.llm_calls == 0 and s_rec.spend.local_tokens == 0
              and s_rec.spend.cpu_core_s > 0 and s_rec.seconds["simulate"] > 0, s_rec)
        check("design: geometry summary has the bounding box, volume and a 6.5 mm hole",
              d_rec.geometry["bbox_mm"] and d_rec.geometry["volume_mm3"] > 0
              and any(abs(h["diameter_mm"] - 6.5) < 0.3 for h in d_rec.geometry["holes"]), d_rec.geometry)
        check("design: the face table is saved next to the STEP file", cache_path(d_rec.step_path).exists())
        check("setup: the choice, with the chosen faces' type and extent, before any solve",
              p_rec.choice and p_rec.interface_faces["support"] and p_rec.interface_faces["load"]
              and all(f["type"] == "Cylinder" and len(f["extent_mm"]) == 3
                      for f in p_rec.interface_faces["support"] + p_rec.interface_faces["load"]), p_rec.interface_faces)
        check("setup: no result record on success, no mesh, signals set", p_rec.result is None and not p_rec.mesh
              and p_rec.signals == {"geometry_fault": False, "hint_delivered": True}, p_rec)
        check("setup: the setup record is in the setup folder", (pathlib.Path(p_rec.setup_dir) / "setup_record.json").exists())
        check("solve: the fidelity is on the record", s_rec.fidelity == "coarse" and s_rec.mesh.get("fidelity") == "coarse", s_rec)
        check("solve: mesh statistics", s_rec.mesh["n_nodes"] > 0 and "shortest_edge_mm" in s_rec.mesh
              and len(s_rec.mesh["shortest_edge_at_mm"]) == 3, s_rec.mesh)
        check("solve: the choice carried over from setup, solver files under the setup folder",
              s_rec.choice == p_rec.choice and s_rec.interface_faces == p_rec.interface_faces
              and (pathlib.Path(p_rec.setup_dir) / "attempt1" / "sim_record.json").exists(), s_rec)
        check("solve: signals are set", s_rec.signals == {"geometry_fault": False, "fixable_by_setup": False}, s_rec.signals)
        check("a stage record round-trips from its file",
              type(s_rec).model_validate_json(pathlib.Path(s_rec.record_path).read_text()) == s_rec)
        check("ledger rows carry the stage: one model call each for design and setup, none for solve",
              len(ledger.rows(design_id="rec_job", stage="design", kind="llm")) == 1
              and len(ledger.rows(design_id="rec_job", stage="setup", kind="llm")) == 1
              and len(ledger.rows(design_id="rec_job", stage="solve", kind="llm")) == 0)
        check("ledger rows carry the stage: mesh and solve are under solve, CAD under design",
              ledger.rows(design_id="rec_job", stage="solve", role="solve")
              and ledger.rows(design_id="rec_job", stage="solve", role="mesh")
              and ledger.rows(design_id="rec_job", stage="design", role="cad"))
        dec = run.controller.workdir / "decisions.jsonl"
        check("decisions are logged with their snapshot, and the file matches", kinds(run) == ["next", "next", "done"]
              and len(dec.read_text().splitlines()) == 3
              and {"reruns", "launches", "local_tokens", "seconds", "signals", "spend"} <= set(run.decisions[0]["snapshot"]),
              run.decisions)

        print("parallel designs, static mode")
        jobs = [mk(f"par{i}") for i in range(4)]
        run = go(jobs, mode="static", name="par1",
                 table={"parallel": {"design": 2, "setup": 2, "solve": 3}, "capacity": {"gpus": 2}})
        res = run.results
        check("four designs, four successes", all(r.status == "success" for r in res.values()), {k: v.reason for k, v in res.items()})
        check("each design's cost is its own 300 tokens", all(r.cost.local_tokens == 300 for r in res.values()),
              {k: v.cost for k, v in res.items()})
        check("the campaign's ledger total is the sum of the designs: 1200 tokens",
              ledger.totals(run_id="par1")["local_tokens"] == 1200, ledger.totals(run_id="par1"))
        allrec = [x for v in run.stages.values() for x in v]
        check("stages overlapped in time", max_overlap(allrec) >= 2, max_overlap(allrec))
        check("completed counts: 4 design, 4 setup, 4 solve",
              [run.outcome.completed.get(s) for s in ("design", "setup", "solve")] == [4, 4, 4], run.outcome.completed)
        check("AuCaM charged the reported local tokens", run.outcome.spent.get("local_tokens") == 1200, run.outcome.spent)

        print("a failure: static mode ends it, rules mode reruns with a hint")
        fake.calls.clear()
        run = go([mk("st1", "a bracket [no-holes]")], mode="static", name="st")
        r = run.results["st1"]
        check("static: the failure is final, with run_job's labels, at setup, before any solve",
              (r.status, r.stage, r.reason, r.job_attempts) == ("failed", "setup", "interface_missing", 1)
              and not any(x.stage == "solve" for x in run.stages["st1"]), r)
        check("static: one Builder call and one setup call", fake.calls["builder"] == 1 and fake.calls["setup"] == 1, fake.calls)
        check("static: decisions next, stop", kinds(run) == ["next", "stop"], kinds(run))
        check("a failed stage makes its workflow count as failed", run.outcome.failed.get("setup") == 1
              and not run.outcome.failed.get("design"), run.outcome.failed)
        fake.calls.clear()
        fake.seen.clear()
        run = go([mk("ru1", "a bracket [no-holes]")], mode="rules", name="ru")
        r = run.results["ru1"]
        check("rules: the rerun's design succeeds and is solved", r.status == "success" and r.job_attempts == 2, r)
        check("rules: decisions next, rerun, next, next, done", kinds(run) == ["next", "rerun", "next", "next", "done"], kinds(run))
        second = fake.builder_prompts()[1]
        check("rules: the rerun prompt carries the previous script and the reason",
              "box(60, 30, 10)" in second and "interface not found" in second and "Change the geometry" in second, second[-300:])
        check("rules: cost covers both designs and both setups: 600 tokens", r.cost.local_tokens == 600, r.cost)
        check("rules: the designs are in try1 and try2", "try2" in r.step_path and
              (run.controller.workdir / "ru1" / "try1").exists())
        check("rules: five stage records, launch numbers per stage",
              [(s.stage, s.launch_no) for s in run.stages["ru1"]]
              == [("design", 1), ("setup", 1), ("design", 2), ("setup", 2), ("solve", 1)],
              [(s.stage, s.launch_no, s.status) for s in run.stages["ru1"]])
        check("rules: the rerun records that it had a hint", run.stages["ru1"][2].hint_given and not run.stages["ru1"][0].hint_given)

        print("rules: a setup rerun after a solve failure, and the stops")
        fake.calls.clear()
        fake.seen.clear()

        def diverging_solver(*a, **kw):          # every solve fails the way a bad face choice can
            return {"status": "failed", "stage": "solve", "error": "solver diverged", "solver_status": "failed",
                    "inputs": {"support_faces": list(a[2]), "load_faces": list(a[3])}, "warnings": [], "metrics": {}}
        run = go([mk("sf1")], mode="rules", name="sf",
                 fns={"solve": lambda *a, **k: solve_stage(*a, simulate=diverging_solver, **k)})
        check("solve failure fixable by a new face choice: the controller reruns the setup, not the design",
              kinds(run)[:3] == ["next", "next", "rerun"] and run.decisions[2]["action"]["stage"] == "setup"
              and fake.calls["builder"] == 1, (kinds(run), fake.calls))
        check("the setup rerun's prompt carries the hint and the temperature went up",
              "did not work" in fake.setup_prompts()[1] and "solver diverged" in fake.setup_prompts()[1]
              and [x[2] for x in fake.seen if x[0] == "setup"][1] > [x[2] for x in fake.seen if x[0] == "setup"][0],
              fake.setup_prompts()[1][-300:])
        check("the same faces chosen again stop the design before a second solve",
              kinds(run) == ["next", "next", "rerun", "stop"] and "repeated_choice" in run.decisions[-1]["action"]["why"]
              and len([s for s in run.stages["sf1"] if s.stage == "solve"]) == 1, (kinds(run), run.decisions[-1]))
        run = go([mk("cap1", "a bracket [always-no-holes]")], mode="rules", name="cap",
                 table={"rules": {**t["rules"], "rerun_cap": 1}})
        r = run.results["cap1"]
        check("rerun cap: stops after one rerun, with the last failure",
              (r.status, r.reason, r.job_attempts) == ("failed", "interface_missing", 2) and kinds(run) == ["next", "rerun", "next", "stop"]
              and "rerun cap" in run.decisions[-1]["action"]["why"], (r, kinds(run)))
        fake.calls.clear()
        run = go([mk("rep1", "a bracket [same-no-holes]")], mode="rules", name="rep")
        r = run.results["rep1"]
        check("repeated design: a rerun that makes the same script stops, before a second setup",
              (r.status, r.reason, r.job_attempts) == ("failed", "interface_missing", 2)
              and kinds(run) == ["next", "rerun", "stop"] and "repeated_design" in run.decisions[-1]["action"]["why"]
              and fake.calls["setup"] == 1, (r, kinds(run), fake.calls))
        run = go([mk("tok1", "a bracket [always-no-holes]")], mode="rules", name="tok",
                 table={"rules": {**t["rules"], "design_token_cap": 200}})
        check("token cap: a design that spent more than the cap is not rerun",
              kinds(run) == ["next", "stop"] and "local tokens" in run.decisions[-1]["action"]["why"], (kinds(run), run.decisions[-1]))

        print("settings reach the stages")
        run = go([mk("fid1")], mode="static", name="fid", settings={"fidelity": "medium"})
        s = of(run, "fid1", "solve")
        check("fidelity medium: on the record and in the mesh", s.fidelity == "medium" and s.mesh.get("fidelity") == "medium"
              and run.results["fid1"].status == "success", (s.fidelity, s.mesh))
        run = go([mk("nod1")], mode="static", name="nod", settings={"max_nodes": 100})
        r, s = run.results["nod1"], of(run, "nod1", "solve")
        check("node limit 100: fails at the mesh, as a geometry fault", (r.status, r.stage, r.reason) == ("failed", "mesh", "simulation")
              and s.signals["geometry_fault"] and s.mesh["n_nodes"] > 100 and r.error.startswith("mesh too fine"), (r, s.mesh))
        run = go([mk("nod2")], mode="rules", name="nod2", settings={"max_nodes": 100})
        check("node limit 100, rules: one design rerun, then the identical design stops it (the fake Builder repeats itself)",
              kinds(run) == ["next", "next", "rerun", "stop"] and run.results["nod2"].job_attempts == 2
              and run.results["nod2"].reason == "simulation", (kinds(run), run.results["nod2"]))

        print("cancel, between stages")
        fake.calls.clear()
        board = CancelBoard()
        board.cancel("cx1", "test")
        run = go([mk("cx1"), mk("cx0")], mode="static", name="cx", board=board)
        r = run.results["cx1"]
        check("cancelled before design: no model call for it, resume at design",
              (r.status, r.stage, r.reason, r.resume_at) == ("cancelled", "design", "cancelled", "design")
              and fake.calls["builder"] == 1 and run.results["cx0"].status == "success", (r, fake.calls))

        def cancel_after(stage_fn, did):
            def wrapped(job, settings, workdir, *a, **kw):
                rec = stage_fn(job, settings, workdir, *a, **kw)
                board.cancel(did, "test")
                return rec
            return wrapped
        fake.calls.clear()
        board = CancelBoard()
        run = go([mk("cx2")], mode="static", name="cx2", board=board, fns={"design": cancel_after(design_stage, "cx2")})
        r = run.results["cx2"]
        check("cancelled between design and setup: no setup call, resume at design",
              (r.status, r.stage, r.resume_at) == ("cancelled", "setup", "design") and fake.calls["setup"] == 0
              and r.step_path and r.cost.local_tokens == 150, (r, fake.calls))
        fake.calls.clear()
        board = CancelBoard()
        run = go([mk("cx5")], mode="static", name="cx5", board=board, fns={"setup": cancel_after(setup_stage, "cx5")})
        r = run.results["cx5"]
        check("cancelled between setup and solve: no solve, the choice is kept, resume at setup",
              (r.status, r.stage, r.resume_at) == ("cancelled", "simulate", "setup") and fake.calls["setup"] == 1
              and of(run, "cx5", "setup").choice and not [x for x in run.stages["cx5"] if x.stage == "solve" and x.mesh]
              and not ledger.rows(design_id="cx5", stage="solve", role="mesh") and r.cost.local_tokens == 300, (r, fake.calls))
        board = CancelBoard()
        board.stop("test stop")
        run = go([mk("cx3"), mk("cx4")], mode="static", name="cx3", board=board)
        check("stop() cancels every design that has not started",
              all(r.status == "cancelled" for r in run.results.values()), run.results)

        print("a workflow that dies without a stage record")
        run = go([mk("lost1")], mode="rules", name="lost", fns={"design": lambda *a, **k: 1 / 0})
        r = run.results["lost1"]
        check("it becomes a failed record with reason workflow_error, and the campaign still ends",
              (r.status, r.stage, r.reason) == ("failed", "design", "workflow_error") and run.outcome.goal_reached
              and run.outcome.failed.get("design") == 1, (r, run.outcome.failed))
        run = go([mk("lost2")], mode="rules", name="lost2", fns={"solve": lambda *a, **k: 1 / 0})
        r = run.results["lost2"]
        check("the same for a solve workflow, named with run_job's stage word",
              (r.status, r.stage, r.reason) == ("failed", "simulate", "workflow_error"), r)

        print("several campaigns in one process")

        async def twice():
            cm = CampaignManager(install_signal_handlers=False)
            tbl = load_table()
            tbl["settings"]["view"] = False
            out = []
            for tag in ("rep_a", "rep_b"):
                out.append(await run_campaign([mk(tag)], mode="static", workdir=tempfile.mkdtemp(dir=work), table=tbl,
                                              name="twice_" + tag, cm=cm, policy_interval_s=0.2, idle_exit_s=60))
            return out
        a, b = asyncio.run(twice())
        check("two campaigns on one CampaignManager both finish", a.results["rep_a"].status == "success"
              and b.results["rep_b"].status == "success" and a.outcome.goal_reached and b.outcome.goal_reached)

        print("the stage functions, called directly")
        job, s0 = mk("dir1"), RunSettings(view=False)
        d = design_stage(job, s0, work / "direct")
        check("design_stage returns a successful record", d.status == "success" and d.try_dir and d.script_sha, d)

        def plain(job, step, vol, workdir=None, max_attempts=3, profile=None, temperature=0.1, seed=None,
                  solve=True, use_schema=True, timeout_s=300, view=None, list_faces=None):
            return run_setup(job, step, vol, workdir=workdir, max_attempts=max_attempts, profile=profile,
                             temperature=temperature, seed=seed, solve=solve, use_schema=use_schema,
                             timeout_s=timeout_s, view=view, list_faces=list_faces)
        got = {}

        def hinted(job, step, vol, workdir=None, max_attempts=3, profile=None, temperature=0.1, seed=None,
                   solve=True, use_schema=True, timeout_s=300, view=None, list_faces=None, hint=None):
            got["hint"] = hint
            return plain(job, step, vol, workdir, max_attempts, profile, temperature, seed, solve, use_schema,
                         timeout_s, view, list_faces)
        p = setup_stage(job, s0, work / "direct", d.try_dir, hint="HINT", setup=plain, list_faces=lambda _: 1 / 0)
        check("the saved face table is used: a broken face lister does not matter", p.status == "success", p)
        check("a setup without a hint parameter is not given one, and the record says so",
              p.hint_given and p.signals["hint_delivered"] is False)
        p = setup_stage(job, s0, work / "direct", d.try_dir, hint="HINT", setup=hinted)
        check("a setup with a hint parameter gets it", got["hint"] == "HINT" and p.signals["hint_delivered"] is True)
        p = setup_stage(job, s0, work / "direct", d.try_dir, hint="HINT")
        check("run_setup itself takes the hint and puts it at the end of the prompt",
              p.signals["hint_delivered"] is True and fake.setup_prompts()[-1].endswith("HINT"), fake.setup_prompts()[-1][-100:])
        check("a second setup on the same design goes to its own setup folder",
              (pathlib.Path(d.try_dir) / "setup").exists() and (pathlib.Path(d.try_dir) / "setup_2").exists())
        visualize.render_record = lambda path: {"ok": True}
        p = setup_stage(job, RunSettings(view=True), work / "direct", d.try_dir)
        check("the picture path is on the setup record", p.view_path and p.view_path.endswith("view.png"), p.view_path)
        sv = solve_stage(job, s0, work / "direct", d.try_dir, p.choice, setup_dir=p.setup_dir, view_path=p.view_path,
                         setup_warnings=["from setup"])
        check("solve_stage carries the picture path and the setup warnings into the result record",
              sv.status == "success" and sv.result["view_path"] == p.view_path and "from setup" in sv.result["warnings"], sv)
        visualize.render_record = real_render
        sv2 = solve_stage(job, s0, work / "direct", d.try_dir, p.choice, setup_dir=p.setup_dir)
        check("a second solve on the same setup goes to its own folder",
              sv2.status == "success" and (pathlib.Path(p.setup_dir) / "attempt1").exists()
              and (pathlib.Path(p.setup_dir) / "attempt1_2").exists())
        sv3 = solve_stage(job, RunSettings(view=False, fidelity="medium"), work / "direct", d.try_dir, p.choice,
                          setup_dir=p.setup_dir)
        check("a re-solve at another fidelity needs no setup call", sv3.status == "success" and sv3.fidelity == "medium"
              and sv3.llm_calls == 0)
        s = setup_stage(job, s0, work / "direct", work / "nowhere")
        check("a missing design is a failed setup record, not an exception", (s.status, s.reason) == ("failed", "exception"), s)
        s = solve_stage(job, s0, work / "direct", work / "nowhere", p.choice)
        check("a missing design is a failed solve record, not an exception", (s.status, s.reason) == ("failed", "exception"), s)
        run_job_view = run_job(job.model_copy(update={"design_id": "dir1"}), workdir=work / "direct", start_at="setup",
                               job_attempts=1, setup_attempts=1, view=False)
        check("run_job can continue from a design made by design_stage", run_job_view.status == "success"
              and "try1" in run_job_view.step_path, run_job_view)
    finally:
        llm._send_anthropic, llm._send_openai = real
        visualize.render_record = real_render
    return report()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("offline").set_defaults(fn=offline)
    p = sub.add_parser("run")
    p.add_argument("case", nargs="*", choices=list(s2.CASES))
    p.add_argument("--all", action="store_true")
    p.add_argument("-n", type=int, default=1)
    p.add_argument("--mode", choices=["static", "rules"], default="rules")
    p.add_argument("--profile", choices=list(llm.config()["profiles"]))
    p.add_argument("--table", help="a value table JSON file (default: value_table.json)")
    p.add_argument("--parallel-design", type=int)
    p.add_argument("--parallel-setup", type=int)
    p.add_argument("--parallel-solve", type=int)
    p.add_argument("--workdir")
    p.set_defaults(fn=cmd_run)
    args = ap.parse_args()
    sys.exit(args.fn(args))
