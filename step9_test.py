"""Step 9 checks: the LLM controller (controller_llm.py and the llm and mixed modes of exec_campaign.py).
Run from the repo root.

  python step9_test.py offline                 pure checks of controller_llm, then campaigns on scripted stage
                                               functions (no CAD, mesher or solver) with a scripted controller
                                               model. Needs aucam installed, like step7_test.py.
  python step9_test.py run CASE [CASE ...]     real models: one execution campaign over the cases
  python step9_test.py threads CASE            time one real solve at 1, 4 and 8 solver threads
  python step9_test.py threads --source DIR    the same on a design an earlier run built (DIR = its design folder)

run takes --mode static|rules|llm|mixed, --goal N (designs that must meet every limit), --spending JSON (with "usd": the cloud dollar cap of the controller),
--profile P, --table PATH, --streams N, --parallel-design N, --parallel-setup N, --parallel-solve N, --workdir DIR, -n repeats.
llm and mixed need ANTHROPIC_API_KEY and a spending budget (default below, cloud dollars included). While an llm or
mixed run is going, a line typed in the terminal goes to the cloud model at once (for example: stop). Every run gets its
own folder, <workdir>/<stamp>/<case>. It prints one line per design, the
decisions by decider, the ledger by role (the controller's overhead is the role "controller") and writes
runs/step9/run_<stamp>.json. Run threads before telling the controller that solver threads help.

step7_test.py offline is the regression test for the static and rules modes and must still pass.
"""
import argparse, datetime, json, os, pathlib, queue, sys, tempfile, threading, time, uuid
import xml.etree.ElementTree as ET

import controller_llm as C
import run_flowchart
import ledger, llm
import scoring as S
import step2_test as s2
from exec_campaign import StageController, load_table, run_campaign_sync
from pipeline import stop_reason
from schemas import Cost, JobSpec, Metrics, ResultRecord
from stage_schemas import RunSettings, StageRecord
from stages import cancelled_result, next_record_path, solve_stage
from step3_test import make_job
from step7_test import check, mk, of, report

OUT = pathlib.Path("runs/step9")
SPEND = {"local_tokens": 600000, "cpu_hours": 4.0, "gpu_hours": 4.0, "usd": 0.10}   # usd: cloud dollars, the controller's own calls

# metric factors against a job's own limits (mass, displacement, safety factor)
QUALITY = {"best": (0.4, 0.4, 2.5), "good": (0.5, 0.5, 2.0), "bad": (1.5, 1.5, 0.5)}


def metrics_for(job, quality):
    r, (fm, fd, fs) = job.requirements, QUALITY[quality]
    return Metrics(mass_g=r.max_mass_g * fm, max_disp_mm=r.max_disp_mm * fd, safety_factor=r.min_safety_factor * fs)


# ---------------- pure checks ----------------
def row(job, did, quality, fid="coarse", state="solved", **kw):
    m = metrics_for(job, quality).model_dump()
    return {"design_id": did, "state": state, "status": "success", "fidelity": fid, "metrics": m,
            "discarded": False, "warnings": 0, "parent": None, **kw}


def dview(**kw):
    d = {"state": "idle", "solved": False, "discarded": False, "terminal": False, "deciding": False, "inflight": None,
         "has_design": True, "has_choice": True, "reruns": 0, "refines": 0, "local_tokens": 0}
    d.update(kw)
    return d


def mkview(designs, kind="failure", trigger="a", **kw):
    v = {"kind": kind, "trigger": trigger, "ended": False, "n_designs": len(designs), "budget_left": True,
         "bounds": C.DEFAULT_BOUNDS, "designs": designs,
         "caps": {"rerun_cap": 2, "refine_cap": 2, "design_token_cap": 150000, "max_designs": 50}}
    v.update(kw)
    return v


def one(raw, view):
    valid, rejected = C.validate_actions([raw], view)
    return valid, rejected


def pure_checks():
    job = mk("p1")
    limits, objectives = C.limits_from_job(job), S.default_objectives()
    r = job.requirements

    print("limits, scores and the goal")
    check("limits come from the job's requirements",
          {l.metric: (l.kind, l.value) for l in limits}
          == {"displacement": ("max", r.max_disp_mm), "mass": ("max", r.max_mass_g),
              "safety_factor": ("min", r.min_safety_factor)})
    rows = [row(job, "g1", "good"), row(job, "g2", "best"), row(job, "b1", "bad"),
            row(job, "x1", "best", discarded=True), {"design_id": "n1", "state": "running:design", "status": "none",
                                                     "fidelity": None, "metrics": {}, "discarded": False,
                                                     "warnings": 0, "parent": None}]
    check("goal count: two feasible, the bad one, the discarded one and the unsolved one do not count",
          C.goal_count(rows, limits, objectives) == 2)
    ranking = C.rank_rows(rows, limits, objectives)
    check("the ranking holds scored, kept designs only, feasible first",
          ranking.ids()[:2] != ["b1"] and set(ranking.ids()) == {"g1", "g2", "b1"} and ranking.ids()[-1] == "b1",
          ranking.ids())
    check("a design that dominates the other is on front 0 and the dominated one is not",
          ranking.get("g2").front == 0 and ranking.get("g1").front == 1)
    check("flagged: an infeasible design, a design on the best front; not a dominated feasible one",
          C.is_flagged(rows, "b1", limits, objectives) and C.is_flagged(rows, "g2", limits, objectives)
          and not C.is_flagged(rows, "g1", limits, objectives))
    check("flagged: a feasible design with warnings",
          C.is_flagged([row(job, "g1", "good", warnings=2), row(job, "g2", "best")], "g1", limits, objectives))
    rep = C.limit_report(metrics_for(job, "bad").model_dump(), limits, "coarse")
    check("limits report: not feasible, three limits, the fidelity is carried",
          not rep["feasible"] and len(rep["limits"]) == 3 and rep["fidelity"] == "coarse"
          and all(not c["ok"] for c in rep["limits"]), rep)

    print("snapshot")
    view = mkview({"g1": dview(solved=True, terminal=True, state="kept"), "b1": dview(solved=True, state="deciding",
                                                                                       deciding=True)},
                  kind="solve", trigger="b1")
    snap = C.build_snapshot(kind="solve", focus={"design_id": "b1"}, rows=rows, limits=limits, objectives=objectives,
                            tbounds=None, goal_k=3, budget={"spending": {"local_tokens": 1}}, resources={},
                            legal=C.legal_actions(view), bounds=C.DEFAULT_BOUNDS, brief=C.brief_from_job(job))
    text = C.snapshot_text("solve", snap)
    check("the snapshot has every block", {"decision_point", "brief", "goal", "budget", "resources", "focus", "designs",
                                           "scores", "legal", "setting_bounds"} <= set(snap), set(snap))
    check("the goal block counts the feasible designs", snap["goal"] == {"feasible_designs_needed": 3,
                                                                          "feasible_now": 2}, snap["goal"])
    check("one score line per scored design, with fidelity", len(snap["scores"]) == 3
          and all(s["fidelity"] == "coarse" for s in snap["scores"]), snap["scores"])
    check("the text is compact JSON after a header line, well under the size target",
          text.startswith("Decision point: solve\n") and json.loads(text.split("\n", 1)[1])["goal"] and len(text) < 14000,
          len(text))

    print("validation, one check per rule")
    fail_view = mkview({"a": dview(deciding=True, reruns=0), "b": dview()}, kind="failure", trigger="a")
    ok, bad = one({"action": "rerun", "design_id": "a", "from_stage": "design", "advice": "thicker"}, fail_view)
    check("a rerun of the design being decided is valid", len(ok) == 1 and not bad, bad)
    check("a rerun of another design is rejected", bool(one({"action": "rerun", "design_id": "b", "from_stage": "design"},
                                                            fail_view)[1]))
    check("a design that does not exist is rejected", bool(one({"action": "cancel", "design_id": "zz"}, fail_view)[1]))
    check("a rerun at the cap is rejected", bool(one({"action": "rerun", "design_id": "a", "from_stage": "design"},
                                                     mkview({"a": dview(deciding=True, reruns=2)}))[1]))
    check("a rerun past the design token cap is rejected",
          bool(one({"action": "rerun", "design_id": "a", "from_stage": "design"},
                   mkview({"a": dview(deciding=True, local_tokens=200000)}))[1]))
    check("a rerun from setup needs a valid design",
          bool(one({"action": "rerun", "design_id": "a", "from_stage": "setup"},
                   mkview({"a": dview(deciding=True, has_design=False)}))[1]))
    check("rerun without from_stage is rejected", bool(one({"action": "rerun", "design_id": "a"}, fail_view)[1]))
    solve_view = mkview({"a": dview(deciding=True, solved=True), "t": dview(terminal=True, solved=True, state="kept")},
                        kind="solve", trigger="a")
    check("keep after a solve is valid", len(one({"action": "keep", "design_id": "a"}, solve_view)[0]) == 1)
    check("keep during a failure decision is rejected", bool(one({"action": "keep", "design_id": "a"}, fail_view)[1]))
    check("refine of a solved design is valid, also of a finished one",
          len(one({"action": "refine", "design_id": "a", "settings": {"fidelity": "fine", "solver_threads": 4}},
                  solve_view)[0]) == 1
          and len(one({"action": "refine", "design_id": "t"}, solve_view)[0]) == 1)
    check("refine of an unsolved design is rejected", bool(one({"action": "refine", "design_id": "a"}, fail_view)[1]))
    check("refine at the refine cap is rejected",
          bool(one({"action": "refine", "design_id": "a"}, mkview({"a": dview(solved=True, refines=2)}, kind="idle",
                                                                  trigger=None))[1]))
    check("refine while a launch of the design runs is rejected",
          bool(one({"action": "refine", "design_id": "a"}, mkview({"a": dview(solved=True, inflight="solve")},
                                                                  kind="idle", trigger=None))[1]))
    check("cancel of a finished unsolved design is rejected",
          bool(one({"action": "cancel", "design_id": "a"}, mkview({"a": dview(terminal=True)}, kind="idle",
                                                                  trigger=None))[1]))
    check("cancel of a design being decided in another call is rejected",
          bool(one({"action": "cancel", "design_id": "b"}, mkview({"a": dview(deciding=True), "b": dview(deciding=True)},
                                                                  trigger="a"))[1]))
    idle_view = mkview({"a": dview(solved=True, terminal=True), "u": dview(terminal=True)}, kind="idle", trigger=None)
    check("a fresh variant is valid", len(one({"action": "launch_variant", "mode": "fresh", "advice": "ribs"},
                                              idle_view)[0]) == 1)
    check("a from_parent variant needs a solved parent",
          len(one({"action": "launch_variant", "mode": "from_parent", "parent_id": "a"}, idle_view)[0]) == 1
          and bool(one({"action": "launch_variant", "mode": "from_parent", "parent_id": "u"}, idle_view)[1])
          and bool(one({"action": "launch_variant", "mode": "from_parent"}, idle_view)[1]))
    two = mkview({"m1": dview(solved=True), "m2": dview(solved=True)}, kind="idle", trigger=None,
                 fix_candidates=["m1", "m2"])
    fix = {"action": "launch_variant", "mode": "from_parent"}
    got = C.validate_actions([{**fix, "why": "m2 misses by a little"}, {**fix, "advice": "stiffen m1"}], two)[0]
    check("a fix without parent_id takes the design its reason or advice names",
          [x.get("parent_id") for x in got] == ["m2", "m1"], got)
    got = C.validate_actions([fix, fix], two)[0]
    check("with no design named, fixes take the fix candidates in order",
          [x.get("parent_id") for x in got] == ["m1", "m2"], got)
    ids = {"a": None, "b": None}
    named = [C.variant_id(ids, "a", "b"), C.variant_id({**ids, "b_v1": "b"}, "a", "b_v1"),
             C.variant_id(ids, "a", None)]
    check("a variant is named after the design it was made from, a planner's new design gets its own id",
          named[:2] == ["b_v1", "b_v2"] and len(named[2]) == 8 and "_" not in named[2] and named[2] not in ids, named)
    order = list(C.ActionIn.model_fields)
    check("mode comes before parent_id in the reply format", order.index("mode") < order.index("parent_id"), order)
    check("a variant is rejected at max_designs", bool(one({"action": "launch_variant", "mode": "fresh"},
                                                           mkview({"a": dview()}, kind="idle", trigger=None,
                                                                  caps={"rerun_cap": 2, "refine_cap": 2,
                                                                        "design_token_cap": 1, "max_designs": 1}))[1]))
    check("nothing is accepted without budget", bool(one({"action": "launch_variant", "mode": "fresh"},
                                                         mkview({"a": dview()}, kind="idle", trigger=None,
                                                                budget_left=False))[1]))
    check("nothing is accepted once the campaign has ended",
          bool(one({"action": "cancel", "design_id": "a"}, mkview({"a": dview()}, ended=True))[1]))
    check("a setting outside its bounds is rejected",
          bool(one({"action": "refine", "design_id": "a", "settings": {"solver_threads": 24}}, solve_view)[1])
          and bool(one({"action": "refine", "design_id": "a", "settings": {"max_nodes": 10}}, solve_view)[1]))
    check("an unknown setting and an unknown field are rejected",
          bool(one({"action": "refine", "design_id": "a", "settings": {"view": True}}, solve_view)[1])
          and bool(one({"action": "keep", "design_id": "a", "bogus": 1}, solve_view)[1]))
    check("advice and why over their length are rejected",
          bool(one({"action": "rerun", "design_id": "a", "from_stage": "design", "advice": "x" * 401}, fail_view)[1])
          and bool(one({"action": "keep", "design_id": "a", "why": "x" * 201}, solve_view)[1]))
    valid, rejected = C.validate_actions(
        [{"action": "cancel", "design_id": "t", "why": "ok"}, {"action": "keep", "design_id": "nope"},
         {"action": "launch_variant", "mode": "fresh"}, {"action": "cancel", "design_id": "t"}], solve_view)
    check("a bad action does not cost the good ones; a second action on one design is rejected",
          [a["action"] for a in valid] == ["cancel", "launch_variant"] and len(rejected) == 2, (valid, rejected))
    check("an empty action list is valid", C.parse_reply('{"actions": []}') == ([], None)
          and C.validate_actions([], solve_view) == ([], []))
    check("a reply that is not JSON, has no actions list or has too many actions is malformed",
          C.parse_reply("sorry")[0] is None and C.parse_reply('{"x": 1}')[0] is None
          and C.parse_reply(json.dumps({"actions": [{"action": "keep"}] * 5}))[0] is None)
    check("a JSON object in a code fence is read", C.parse_reply('```json\n{"actions": []}\n```')[0] == [])
    legal = C.legal_actions(solve_view)
    check("legal actions: keep and refine for the design being decided, a fresh variant, a from_parent list",
          "keep" in legal["designs"]["a"] and "refine" in legal["designs"]["a"] and "fresh" in legal["launch_variant"]
          and any(isinstance(v, dict) and "a" in v["from_parent"] for v in legal["launch_variant"]), legal)
    d, note = C.parse_start('{"defaults": {"design": {"design_temperature": 0.7}, "solve": {"fidelity": "medium"}, '
                            '"setup": {"setup_temperature": 9}}}', C.DEFAULT_BOUNDS)
    check("start settings: valid ones kept, an out-of-bounds stage dropped and named",
          d == {"design": {"design_temperature": 0.7}, "solve": {"fidelity": "medium"}} and "setup" in note, (d, note))

    print("operator messages, GPU slots")
    user_view = mkview({"a": dview(solved=True)}, kind="user", trigger=None)
    idle_view2 = mkview({"a": dview(solved=True)}, kind="idle", trigger=None)
    check("stop is valid at an operator message decision and nowhere else",
          len(one({"action": "stop", "why": "asked"}, user_view)[0]) == 1
          and bool(one({"action": "stop"}, idle_view2)[1]) and bool(one({"action": "stop"}, fail_view)[1]))
    check("legal actions list stop only at an operator message decision",
          C.legal_actions(user_view).get("stop") is True and "stop" not in C.legal_actions(idle_view2))
    busy = mkview({"a": dview(solved=True)}, kind="idle", trigger=None, gpu_free=False)
    check("a new variant is rejected when no GPU slot is free, but not when the operator asked",
          bool(one({"action": "launch_variant", "mode": "fresh"}, busy)[1])
          and len(one({"action": "launch_variant", "mode": "fresh"}, {**busy, "kind": "user"})[0]) == 1
          and C.legal_actions(busy)["launch_variant"] == [])
    check("from_parent is not offered while no design is solved",
          C.legal_actions(mkview({"a": dview()}, kind="idle", trigger=None))["launch_variant"] == ["fresh"])
    check("the model's message to the operator is read, trimmed and cut at its length; none when absent",
          C.reply_message('{"actions": [], "message": "  hi  "}') == "hi" and C.reply_message('{"actions": []}') is None
          and len(C.reply_message(json.dumps({"actions": [], "message": "x" * 900}))) == C.MAX_MESSAGE)
    snap2 = C.build_snapshot(kind="user", focus={"new_operator_messages": ["stop"]}, rows=rows, limits=limits,
                             objectives=objectives, tbounds=None, goal_k=3, budget={}, resources={}, legal={},
                             bounds=C.DEFAULT_BOUNDS, brief={}, user=[{"at_s": 5, "text": "stop"}])
    check("operator messages are in the snapshot when there are some, and only then",
          snap2["operator_messages"] == [{"at_s": 5, "text": "stop"}] and "operator_messages" not in snap)

    print("fix candidates")
    near = metrics_for(job, "good").model_dump()
    near["max_disp_mm"] = r.max_disp_mm * 1.17          # misses displacement by 17%, has mass and safety to spare
    far = metrics_for(job, "bad").model_dump()
    frows = [row(job, "m1", "good", metrics=near), row(job, "f1", "bad", metrics=far), row(job, "g2", "best")]
    franking = C.rank_rows(frows, limits, objectives)
    flegal = {"designs": {}, "launch_variant": ["fresh", {"from_parent": ["m1", "f1", "g2"]}]}
    fc = C.fix_candidates(frows, limits, franking, flegal)
    check("only the near miss is a fix candidate: not the far miss, not the feasible one",
          [x["design"] for x in fc] == ["m1"], fc)
    check("it names what is missed, in percent, and what is spare",
          set(fc[0]["misses"]) == {"displacement"} and abs(fc[0]["misses"]["displacement"]["over_pct"] - 17.0) < 0.5
          and {"mass", "safety_factor"} <= set(fc[0]["spare"]) and fc[0]["spare"]["mass"]["spare"] > 0, fc)
    check("a design that cannot be a parent now is not a candidate",
          C.fix_candidates(frows, limits, franking, {"designs": {}, "launch_variant": ["fresh"]}) == [])
    snap3 = C.build_snapshot(kind="idle", focus={"idle": ["gpu"]}, rows=frows, limits=limits, objectives=objectives,
                             tbounds=None, goal_k=3, budget={}, resources={}, legal=flegal, bounds=C.DEFAULT_BOUNDS,
                             brief={})
    check("the snapshot carries fix_candidates when there are some, and not otherwise",
          [x["design"] for x in snap3["fix_candidates"]] == ["m1"] and "fix_candidates" not in snap)
    capped = mkview({"a": dview(solved=True, fixes=2), "b": dview(solved=True, fixes=1)}, kind="idle", trigger=None)
    capped["caps"]["fix_cap"] = 2
    check("a parent that already has fix_cap fixes is refused, one below the cap is not",
          bool(one({"action": "launch_variant", "mode": "from_parent", "parent_id": "a"}, capped)[1])
          and len(one({"action": "launch_variant", "mode": "from_parent", "parent_id": "b"}, capped)[0]) == 1)

    print("hints")
    check("hint: code text plus the model's note; none when both are empty",
          C.compose_hint("BASE", " thicker ") == "BASE\n\nController note: thicker" and C.compose_hint(None, None) is None
          and C.compose_hint(None, "n") == "Controller note: n")
    report_bad = C.limit_report(metrics_for(job, "bad").model_dump(), limits, "coarse")
    h = C.variant_hint("from_parent", "SCRIPT-OF-PARENT", report_bad, "cut mass")
    check("from_parent hint: the parent's script, its limit gaps, the note",
          "SCRIPT-OF-PARENT" in h and "not met" in h and h.endswith("Controller note: cut mass"), h)
    check("fresh hint: no script, only the note, or nothing", C.variant_hint("fresh", None, None, None) is None
          and C.variant_hint("fresh", None, None, "ribs") == "Controller note: ribs")


# ---------------- scripted stages and a scripted model ----------------
class Stages:
    """Stage functions with no model, CAD or solver. rule(design_id, stage, launch_no, settings) returns a dict:
    status "failed" and a reason, and for a solve a quality (see QUALITY). Everything else succeeds."""

    def __init__(self, work, rule=None, delay=0.05):
        self.work, self.rule, self.delay = pathlib.Path(work), rule or (lambda *a: {}), delay
        self.calls = []          # (design_id, stage, launch_no, settings, hint)
        self.scripts = {}
        self.lock = threading.Lock()

    def _rec(self, job, settings, stage, n, status, hint, ledger_rows=True, **extra):
        lid = uuid.uuid4().hex[:8]
        path = next_record_path(self.work / job.design_id, stage)
        if ledger_rows:
            with ledger.tags(design_id=job.design_id, round=job.round, stage=stage, launch_id=lid, run_id=self.run_id):
                if stage == "solve":
                    ledger.record_tool("solve", 1.0, cores=settings.solver_threads)
                else:
                    ledger.write("llm", role="builder" if stage == "design" else "setup", profile="hybrid",
                                 backend="ollama", placement="local", temperature=None, seed=None, model="fake",
                                 ok=True, finish_reason="stop", seconds=0.01, input_tokens=70, output_tokens=30,
                                 cache_write_tokens=0, cache_read_tokens=0, gpu_s=0.0, usd=0.0)
        spend = Cost(local_tokens=0 if stage == "solve" else 100, cpu_core_s=1.0 if stage == "solve" else 0.0)
        rec = StageRecord(design_id=job.design_id, stage=stage, launch_id=lid, launch_no=n, status=status,
                          settings=settings, hint_given=hint is not None, started_at=time.time(),
                          ended_at=time.time(), seconds={{"design": "design", "setup": "setup",
                                                          "solve": "simulate"}[stage]: 0.1},
                          spend=spend, record_path=str(path), **extra)
        path.write_text(rec.model_dump_json(indent=2))
        return rec

    def _start(self, job, stage, n, settings, hint, cancel, run_id):
        self.run_id = run_id
        with self.lock:
            self.calls.append((job.design_id, stage, n, settings, hint))
        time.sleep(self.delay)
        why = stop_reason(cancel)
        if why:
            return self._rec(job, settings, stage, n, "cancelled", hint, ledger_rows=False, reason="cancelled",
                             error=f"cancelled before {stage}: {why}",
                             result=cancelled_result(job, "simulate" if stage == "solve" else stage, why).model_dump())
        return None

    def design(self, job, settings, workdir, *, hint=None, launch_no=1, cancel=None, run_id=None):
        done = self._start(job, "design", launch_no, settings, hint, cancel, run_id)
        if done is not None:
            return done
        d = self.work / job.design_id
        d.mkdir(parents=True, exist_ok=True)
        script = d / f"script{launch_no}.py"
        script.write_text(f"# script of {job.design_id} number {launch_no}\n")
        self.scripts[job.design_id] = str(script)
        info = dict(try_dir=str(d / f"try{launch_no}"), script_path=str(script), script_sha=f"sha-{job.design_id}-{launch_no}")
        o = self.rule(job.design_id, "design", launch_no, settings)
        if o.get("status") == "failed":
            res = ResultRecord(design_id=job.design_id, round=job.round, status="failed", stage="design",
                               reason=o.get("reason", "gate"), error=o.get("error", "no valid solid"))
            return self._rec(job, settings, "design", launch_no, "failed", hint, reason=res.reason, error=res.error,
                             result=res.model_dump(), **info)
        return self._rec(job, settings, "design", launch_no, "success", hint, step_path=str(script.with_suffix(".step")),
                         geometry={"bbox_mm": [60, 30, 10], "volume_mm3": 18000.0, "n_faces": 12, "n_cylinders": 2,
                                   "holes": []}, **info)

    def setup(self, job, settings, workdir, try_dir, *, hint=None, launch_no=1, cancel=None, run_id=None):
        done = self._start(job, "setup", launch_no, settings, hint, cancel, run_id)
        if done is not None:
            return done
        o = self.rule(job.design_id, "setup", launch_no, settings)
        if o.get("status") == "failed":
            res = ResultRecord(design_id=job.design_id, round=job.round, status="failed", stage="setup",
                               reason=o.get("reason", "invalid_choice"), error=o.get("error", "bad faces"))
            return self._rec(job, settings, "setup", launch_no, "failed", hint, reason=res.reason, error=res.error,
                             result=res.model_dump(), try_dir=try_dir,
                             signals={"geometry_fault": False, "hint_delivered": True})
        return self._rec(job, settings, "setup", launch_no, "success", hint, try_dir=try_dir,
                         choice={"support_faces": [launch_no], "load_faces": [10 + launch_no]},
                         setup_dir=str(self.work / job.design_id / "setup"),
                         signals={"geometry_fault": False, "hint_delivered": True})

    def solve(self, job, settings, workdir, try_dir, choice, *, setup_dir=None, view_path=None, setup_warnings=(),
              hint=None, launch_no=1, cancel=None, run_id=None):
        done = self._start(job, "solve", launch_no, settings, hint, cancel, run_id)
        if done is not None:
            return done
        o = self.rule(job.design_id, "solve", launch_no, settings)
        common = dict(try_dir=try_dir, script_path=self.scripts.get(job.design_id), choice=choice,
                      setup_dir=setup_dir, fidelity=settings.fidelity)
        if o.get("status") == "failed":
            res = ResultRecord(design_id=job.design_id, round=job.round, status="failed", stage="mesh",
                               reason="simulation", error=o.get("error", "mesh too fine"))
            return self._rec(job, settings, "solve", launch_no, "failed", hint, reason="simulation", error=res.error,
                             result=res.model_dump(), signals={"geometry_fault": False, "fixable_by_setup": False},
                             **common)
        res = ResultRecord(design_id=job.design_id, round=job.round, status="success", stage="results",
                           metrics=metrics_for(job, o.get("quality", "good")))
        return self._rec(job, settings, "solve", launch_no, "success", hint, result=res.model_dump(),
                         mesh={"n_nodes": 1000, "fidelity": settings.fidelity},
                         signals={"geometry_fault": False, "fixable_by_setup": False}, **common)

    def of(self, design_id, stage):
        return [c for c in self.calls if c[0] == design_id and c[1] == stage]


class Brain:
    """The scripted controller model. fn(snapshot dict) returns a reply dict, a text, an exception to raise, or
    None for "nothing to say" (an empty actions list, or empty defaults at the start)."""

    def __init__(self, fn, cpu=False):
        self.fn, self.snaps, self.lock = fn, [], threading.Lock()
        self.cpu = cpu           # llm_control: send every solve to the CPU

    def __call__(self, s, messages, temperature, seed, schema):
        if s["role"] != "controller":
            raise AssertionError(f"a model call for role {s['role']!r}: the stages are scripted")
        snap = json.loads(messages[1]["content"].split("\n", 1)[1])
        if snap["decision_point"] == "schedule":          # llm_control: start everything that waits
            cpu = [w["id"] for w in snap["waiting"] if self.cpu and w["stage"] == "solve"]
            reply = json.dumps({"start": [w["id"] for w in snap["waiting"] if w["id"] not in cpu],
                                "start_on_cpu": cpu, "why": "scripted"})
            return llm.Reply(reply, s["backend"], s["model"], 300, 20, 0, 0, "stop")
        with self.lock:
            self.snaps.append(snap)
        out = self.fn(snap)
        if isinstance(out, BaseException):
            raise out
        if out is None:
            out = {"defaults": {}} if snap["decision_point"] == "start" else {"actions": []}
        return llm.Reply(out if isinstance(out, str) else json.dumps(out), s["backend"], s["model"], 3000, 200, 0, 0,
                         "stop")


def acts(*a):
    return {"actions": list(a)}


def campaign_checks(work, holder):
    def go(jobs, fn, mode="llm", rule=None, spending=None, table=None, interval=0.2, idle_exit=60, delay=0.05,
           feed=None, cpu=False):
        stages, brain = Stages(tempfile.mkdtemp(dir=work), rule, delay), Brain(fn, cpu)
        holder["brain"] = brain
        t = load_table()
        t["controller"]["llm_control"] = False          # these tests check the rules and caps
        for k, v in (table or {}).items():
            t[k] = {**t[k], **v} if isinstance(v, dict) and isinstance(t.get(k), dict) else v
        t["settings"]["view"] = False
        run = run_campaign_sync(jobs, mode=mode, workdir=tempfile.mkdtemp(dir=work), table=t,
                                name=f"s9_{uuid.uuid4().hex[:6]}", policy_interval_s=interval, idle_exit_s=idle_exit,
                                spending=spending or SPEND, user_feed=feed,
                                fns={"design": stages.design, "setup": stages.setup, "solve": stages.solve})
        return run, stages, brain

    def deciders(run):
        return [d.get("decider") for d in run.decisions]

    def llm_rows(run):
        """The model's decisions about stages: the start call's row (kind "start", no design) is left out."""
        return [d for d in run.decisions if d.get("decider") == "llm" and (d.get("controller") or {}).get("kind") == "stage"]

    print("modes, guards")
    for bad in ("llm", "mixed"):
        try:
            StageController([mk("g1")], mode=bad, workdir=work / "g")
            check(f"mode {bad!r} without a spending budget is refused", False)
        except ValueError:
            check(f"mode {bad!r} without a spending budget is refused", True)
    try:
        go([mk("g2")], lambda s: None, idle_exit=10)
        check("an idle_exit_s shorter than the decision timeout is refused", False)
    except ValueError:
        check("an idle_exit_s shorter than the decision timeout is refused", True)
    try:
        StageController([mk("g3"), mk("g4").model_copy(update={"requirements": mk("g4").requirements.model_copy(
            update={"max_mass_g": 1.0})})], mode="llm", workdir=work / "g", spending=SPEND)
        check("jobs with different requirements are refused in llm mode", False)
    except ValueError:
        check("jobs with different requirements are refused in llm mode", True)

    print("static and rules are unchanged by the new code")
    run, st, _ = go([mk("u1")], lambda s: None, mode="rules",
                    rule=lambda d, s, n, x: {"status": "failed"} if (s, n) == ("design", 1) else {})
    check("rules mode: rerun, next, next, done; no controller call",
          [d["action"]["kind"] for d in run.decisions] == ["rerun", "next", "next", "done"]
          and run.controller.n_calls == 0 and run.results["u1"].status == "success" and run.end_reason == "all_finished",
          [d["action"] for d in run.decisions])

    print("llm_control: the model starts the launches")
    run, st, _ = go([mk("lc1"), mk("lc2")], lambda s: None, table={"controller": {"llm_control": True}})
    check("both designs solve, and the model's scheduling answers are logged",
          all(r.status == "success" for r in run.results.values())
          and (run.controller.workdir / "schedule.jsonl").is_file(),
          {k: v.reason for k, v in run.results.items()})
    run, st, _ = go([mk("lc3")], lambda s: None, table={"controller": {"llm_control": True}}, cpu=True)
    check("a solve the model puts in start_on_cpu runs with solve_device cpu",
          run.results["lc3"].status == "success" and st.of("lc3", "solve")[0][3].solve_device == "cpu"
          and st.of("lc3", "design")[0][3].solve_device == "gpu", [c[:3] for c in st.calls])

    print("llm: a rerun with a hint the model adds to")
    job = mk("r1")

    def brain_rerun(s):
        f = s["focus"] if "focus" in s else {}
        if s["decision_point"] == "failure":
            return acts({"action": "rerun", "design_id": "r1", "from_stage": "design", "advice": "make the plate thicker",
                         "why": "gate failed"})
        if s["decision_point"] == "solve":
            return acts({"action": "keep", "design_id": "r1", "why": "feasible"})
        return None
    run, st, brain = go([job], brain_rerun, rule=lambda d, s, n, x: {"status": "failed"} if (s, n) == ("design", 1) else {})
    hint = st.of("r1", "design")[1][4] or ""
    check("the model's rerun is applied: second design launch, the result is a success",
          len(st.of("r1", "design")) == 2 and run.results["r1"].status == "success", st.calls)
    check("the hint is the code's text (the failing script, the error) plus the model's note",
          "script of r1 number 1" in hint and "no valid solid" in hint and hint.endswith("Controller note: make the plate thicker"),
          hint)
    row0 = llm_rows(run)[0]
    check("the log holds decider llm, the proposed and applied actions, the rules' own suggestion and the call file",
          row0["action"]["kind"] == "rerun" and len(row0["applied"]) == 1 and row0["proposed"]
          and row0["rules_would"]["kind"] == "rerun" and pathlib.Path(row0["controller"]["file"]).exists(), row0)
    full = json.loads(pathlib.Path(row0["controller"]["file"]).read_text())
    check("the call file holds the full snapshot and the reply", full["snapshot"]["decision_point"] == "failure"
          and "actions" in (full["reply"] or ""), full.keys())
    check("with the goal not met and nothing more to do the campaign ends with no_further_work",
          run.end_reason == "no_further_work" and run.dispositions["r1"] == "kept", (run.end_reason, run.dispositions))
    cr = ledger.rows(run_id=run.controller.campaign_name, role="controller", kind="llm")
    check("controller overhead is in the ledger, one row per call, and not in the design's cost",
          len(cr) == run.controller.n_calls >= 3 and all(r["usd"] > 0 for r in cr)
          and run.results["r1"].cost.usd == 0.0, (len(cr), run.controller.n_calls, run.results["r1"].cost))

    print("llm: the first-launch settings from the start call")
    seen = {}

    def brain_start(s):
        if s["decision_point"] == "start":
            return {"defaults": {"design": {"design_temperature": 0.7}, "solve": {"fidelity": "medium"},
                                 "setup": {"setup_temperature": 9.0}}, "why": "test"}
        if s["decision_point"] == "solve":
            return acts({"action": "keep", "design_id": "s1"})
        return None
    run, st, _ = go([mk("s1")], brain_start)
    check("design and solve launches use the start call's settings; the out-of-bounds stage uses the table's",
          st.of("s1", "design")[0][3].design_temperature == 0.7 and st.of("s1", "solve")[0][3].fidelity == "medium"
          and st.of("s1", "setup")[0][3].setup_temperature == 0.1, st.calls)
    check("the start decision is logged first", run.decisions[0]["controller"]["kind"] == "start")

    print("llm: timeouts and bad answers leave the run unchanged; mixed falls back to the rules")
    fail_first = lambda d, s, n, x: {"status": "failed"} if (s, n) == ("design", 1) else {}

    def brain_slow(s):
        if s["decision_point"] == "failure":
            time.sleep(3.0)
            return acts({"action": "rerun", "design_id": "t1", "from_stage": "design"})
        return None
    run, st, _ = go([mk("t1")], brain_slow, rule=fail_first, table={"controller": {"decide_timeout_s": 1.0}})
    check("llm, a late answer: the design ends with its failure, one fallback counted, the late answer is ignored",
          run.results["t1"].status == "failed" and len(st.of("t1", "design")) == 1 and run.fallbacks >= 1
          and any(str(x).startswith("fallback: timeout") for x in deciders(run)), (deciders(run), run.fallbacks))
    for label, out in (("an API error", RuntimeError("boom")), ("text that is not JSON", "I think you should rerun")):
        run, st, _ = go([mk("t2")], lambda s, out=out: out if s["decision_point"] == "failure" else None, rule=fail_first)
        check(f"llm, {label}: the design ends with its failure and the fallback is counted",
              run.results["t2"].status == "failed" and run.fallbacks >= 1
              and any(str(x).startswith("fallback") for x in deciders(run)), deciders(run))

    def both_fail_twice(d, s, n, x):
        return {"status": "failed"} if s == "design" and n <= 2 else {}
    run, st, _ = go([mk("m1")], lambda s: acts({"action": "keep", "design_id": "m1"}) if s["decision_point"] == "solve"
                    else (time.sleep(3.0) if s["decision_point"] == "failure" else None),
                    mode="mixed", rule=both_fail_twice, table={"controller": {"decide_timeout_s": 1.0}})
    check("mixed: the first failure is the rules' (no call), the second goes to the model, which times out, "
          "and the rules rerun again",
          deciders(run)[0] == "rules" and any("-> rules" in str(x) for x in deciders(run))
          and len(st.of("m1", "design")) == 3 and run.results["m1"].status == "success" and run.fallbacks >= 1,
          (deciders(run), len(st.of("m1", "design"))))

    print("llm: a reply with one bad action and one good one")

    def brain_mixed_reply(s):
        if s["decision_point"] == "failure":
            return acts({"action": "rerun", "design_id": "nope", "from_stage": "design"},
                        {"action": "rerun", "design_id": "p1", "from_stage": "design", "advice": "x"})
        if s["decision_point"] == "solve":
            return acts({"action": "keep", "design_id": "p1"})
        return None
    run, st, _ = go([mk("p1")], brain_mixed_reply, rule=fail_first)
    row0 = llm_rows(run)[0]
    check("the good action is applied and the bad one is logged with its reasons",
          len(row0["applied"]) == 1 and len(row0["rejected"]) == 1 and row0["rejected"][0]["reasons"]
          and len(st.of("p1", "design")) == 2, row0)

    print("llm: refine re-solves without a model call")

    def brain_refine(s):
        if s["decision_point"] == "solve":
            if s["focus"]["fidelity"] == "coarse":
                return acts({"action": "refine", "design_id": "f1", "settings": {"fidelity": "fine", "solver_threads": 4},
                             "why": "promising"})
            return acts({"action": "keep", "design_id": "f1"})
        return None
    run, st, _ = go([mk("f1")], brain_refine)
    solves = st.of("f1", "solve")
    check("two solves, the second at fine with 4 threads; one design and one setup launch only",
          len(solves) == 2 and solves[1][3].fidelity == "fine" and solves[1][3].solver_threads == 4
          and len(st.of("f1", "design")) == 1 and len(st.of("f1", "setup")) == 1, st.calls)
    check("the design ends with the fine result, kept; refines counted",
          run.controller.designs["f1"].best_solve.fidelity == "fine" and run.controller.designs["f1"].refines == 1
          and run.dispositions["f1"] == "kept")
    later = [x for snap in run_snaps(run)[-1:] for x in snap.get("scores", [])]
    check("the snapshot of the last solve decision scores the design at its best fidelity so far, fine",
          bool(later) and all(x["fidelity"] == "fine" for x in later), later)

    print("llm: a failed refine ends the design with its best earlier solve")
    run, st, _ = go([mk("f2")], lambda s: acts({"action": "refine", "design_id": "f2",
                                                "settings": {"fidelity": "fine"}}) if s["decision_point"] == "solve" else None,
                    rule=lambda d, s, n, x: {"status": "failed"} if (s, n) == ("solve", 2) else {})
    check("the refine failed, the coarse solve's result stands and no second decision was asked",
          run.results["f2"].status == "success" and run.dispositions["f2"] == "kept"
          and len(st.of("f2", "solve")) == 2 and run.controller.designs["f2"].best_solve.fidelity == "coarse")

    print("llm: variants, fresh and from_parent")
    asked = {"fresh": False, "parent": False}

    def brain_variants(s):
        if s["decision_point"] == "solve":
            return acts({"action": "keep", "design_id": s["focus"]["design_id"]})
        if s["decision_point"] == "idle":
            lv = s["legal"]["launch_variant"]            # what the code offers now: a GPU slot must be free
            parents = [x for x in lv if isinstance(x, dict)]
            if not asked["fresh"] and "fresh" in lv:
                asked["fresh"] = True
                return acts({"action": "launch_variant", "mode": "fresh", "advice": "try ribs", "why": "explore"})
            if asked["fresh"] and not asked["parent"] and parents and "v1" in parents[0]["from_parent"]:
                asked["parent"] = True
                return acts({"action": "launch_variant", "mode": "from_parent", "parent_id": "v1", "advice": "cut mass",
                             "why": "fix"})
        return None
    run, st, _ = go([mk("v1")], brain_variants, table={"goal": {"feasible_designs": 9}})
    v1, v2 = run.controller.designs.get("v1_v1"), run.controller.designs.get("v1_v2")
    check("two variants were made, with new ids", v1 is not None and v2 is not None, list(run.results))
    h1, h2 = st.of("v1_v1", "design")[0][4] or "", st.of("v1_v2", "design")[0][4] or ""
    check("fresh: new seed, no parent, no parent script in the hint, the same requirements",
          v1.job.seed != run.controller.designs["v1"].job.seed and v1.job.parent_ids == [] and v1.parent is None
          and "script of v1" not in h1 and h1 == "Controller note: try ribs"
          and v1.job.requirements == run.controller.designs["v1"].job.requirements)
    check("from_parent: the parent's script and its limit gaps are in the hint, with the note; the parent is recorded",
          v2.job.parent_ids == ["v1"] and v2.parent == "v1" and "script of v1 number 1" in h2 and "limit" in h2
          and h2.endswith("Controller note: cut mass"), h2)
    check("the parent's own result is unchanged and all three designs finished",
          run.results["v1"].status == "success" and all(r.status == "success" for r in run.results.values()))

    print("llm: the goal ends the campaign")
    run, st, _ = go([mk(f"k{i}") for i in range(4)],
                    lambda s: acts({"action": "keep", "design_id": s["focus"]["design_id"]})
                    if s["decision_point"] == "solve" else None, table={"goal": {"feasible_designs": 2}})
    feas = [r for r in run.results.values() if r.status == "success"]
    check("requirements met: end_reason, at least two designs, no design left open",
          run.end_reason == "requirements_met" and len(feas) >= 2 and all(r is not None for r in run.results.values())
          and run.controller.ended and run.outcome.goal_reached, (run.end_reason, {d: r.status for d, r in run.results.items()}))
    check("the remaining budget is reported", set(run.remaining) == set(SPEND), run.remaining)

    print("llm: compute runs out")
    run, st, _ = go([mk(f"c{i}") for i in range(3)], lambda s: None, spending={"local_tokens": 450},
                    table={"goal": {"feasible_designs": 9}})
    check("the campaign ends on the budget; every design has a result and unfinished ones are labelled",
          run.end_reason != "requirements_met" and all(r is not None for r in run.results.values())
          and all(r.status == "cancelled" and r.reason.startswith("campaign_") for r in run.results.values()
                  if r.status == "cancelled"), (run.end_reason, {d: (r.status, r.reason) for d, r in run.results.items()}))

    print("llm: the author's example timeline")
    state = {"idle": 0, "variant": False}

    def rule(d, stage, n, settings):
        if d in ("D4", "D5") and stage == "design":
            return {"status": "failed", "reason": "gate"}
        if d == "D3" and stage == "design" and n == 1:
            return {"status": "failed", "reason": "gate"}
        if d == "D1" and stage == "solve":
            return {"quality": "best"}
        if d == "D2" and stage == "solve":
            return {"quality": "bad"}
        return {}

    def timeline(s):
        dp, f = s["decision_point"], s.get("focus", {})
        did = f.get("design_id")
        if dp == "failure" and did == "D3":
            return acts({"action": "rerun", "design_id": "D3", "from_stage": "design", "advice": "add ribs near the hole",
                         "why": "geometry"})
        if dp == "failure" and did in ("D4", "D5"):
            return acts({"action": "cancel", "design_id": did, "why": "stuck failing"})
        if dp == "solve" and did == "D2":
            return acts({"action": "cancel", "design_id": "D2", "why": "dominated, infeasible"})
        if dp == "solve" and did == "D1" and f["fidelity"] == "coarse":
            return acts({"action": "refine", "design_id": "D1", "settings": {"fidelity": "fine", "solver_threads": 4},
                         "why": "lowest mass so far"})
        if dp == "solve":
            return acts({"action": "keep", "design_id": did})
        if dp == "idle":
            state["idle"] += 1
            if "fresh" in s["legal"]["launch_variant"] and not state["variant"]:
                state["variant"] = True
                return acts({"action": "launch_variant", "mode": "fresh", "why": "a GPU slot is free"})
        return None
    run, st, _ = go([mk(f"D{i}") for i in range(1, 6)], timeline, rule=rule, table={"goal": {"feasible_designs": 9}})
    d1 = st.of("D1", "solve")
    check("D1: refined to fine with 4 threads, then kept",
          len(d1) == 2 and d1[1][3].fidelity == "fine" and d1[1][3].solver_threads == 4 and run.dispositions["D1"] == "kept")
    check("D3: rerun from design with the model's advice in the hint, then solved",
          len(st.of("D3", "design")) == 2 and "add ribs near the hole" in (st.of("D3", "design")[1][4] or "")
          and run.results["D3"].status == "success")
    check("D2: discarded, its result kept on record", run.dispositions["D2"] == "discarded"
          and run.results["D2"].status == "success")
    check("D4 and D5: discarded after their failures", run.dispositions["D4"] == "discarded"
          and run.dispositions["D5"] == "discarded" and run.results["D4"].status == "failed")
    check("an idle decision launched a variant", "D1_v1" in run.results and run.results["D1_v1"].status == "success",
          list(run.results))
    check("the goal was not met, so the campaign ended for lack of further work, with no stop action anywhere",
          run.end_reason == "no_further_work", run.end_reason)
    svg = run_flowchart.build_svg(run.controller.workdir)
    try:
        ET.fromstring(svg)
        well_formed = True
    except ET.ParseError as e:
        well_formed = repr(e)
    check("the run's flowchart is well-formed SVG with a lane for every design",
          well_formed is True and all(d[:11] in svg for d in run.results), well_formed)

    more_campaign_checks(work, holder, go)


def more_campaign_checks(work, holder, go):
    print("operator messages in a campaign")
    feed, sent = queue.Queue(), {"n": 0}

    def brain_user(s):
        dp = s["decision_point"]
        if dp == "solve":
            if not sent["n"]:
                sent["n"] = 1
                feed.put("stop now, that is enough for today")
            return acts({"action": "keep", "design_id": s["focus"]["design_id"]})
        if dp == "user":
            msgs = s.get("operator_messages") or []
            return {"actions": [{"action": "stop", "why": "the operator asked"}],
                    "message": f"Stopping after {len(msgs)} message(s)."}
        return None
    run, st, brain = go([mk(f"u{i}") for i in range(3)], brain_user, table={"goal": {"feasible_designs": 9}}, feed=feed)
    events = (run.controller.workdir / "events.txt").read_text()
    user_snaps = [x for x in brain.snaps if x["decision_point"] == "user"]
    check("a typed message goes to the model at once and its stop ends the campaign",
          run.end_reason == "stopped_by_user" and len(user_snaps) == 1
          and user_snaps[0]["operator_messages"][-1]["text"].startswith("stop now")
          and user_snaps[0]["legal"].get("stop") is True, (run.end_reason, len(user_snaps)))
    check("the terminal shows the message, the model's reply and the end",
          "you: stop now" in events and "LLM -> you: Stopping after 1 message(s)." in events
          and "you asked the model to stop" in events, events[-600:])
    check("every design has a result after a stop", all(r is not None for r in run.results.values()),
          {d: r for d, r in run.results.items()})

    print("llm: the cloud dollar cap ends the campaign")
    run, st, brain = go([mk(f"d{i}") for i in range(3)], lambda s: None,
                        spending={"local_tokens": 600000, "cpu_hours": 4.0, "gpu_hours": 4.0, "usd": 0.0009},
                        table={"goal": {"feasible_designs": 9}})
    check("calls stop at the dollar cap and the campaign ends as compute_exhausted",
          run.end_reason == "compute_exhausted" and run.controller.n_calls <= 6
          and all(r is not None for r in run.results.values()), (run.end_reason, run.controller.n_calls))
    check("the remaining dollars are reported",
          "usd" in run.remaining and run.remaining["usd"] < 0.0003, run.remaining)

    print("llm: a refine that failed on the node limit is not repeated at the same max_nodes")

    tried = {"n": 0}

    def brain_floor(s):
        dp = s["decision_point"]
        if dp == "solve":
            return acts({"action": "refine", "design_id": "n1", "settings": {"fidelity": "fine"}})
        if dp == "idle" and tried["n"] == 0 and "refine" in (s["legal"]["designs"].get("n1") or []):
            tried["n"] = 1
            return acts({"action": "refine", "design_id": "n1", "settings": {"fidelity": "medium"}})
        return None
    run, st, _ = go([mk("n1")], brain_floor, table={"goal": {"feasible_designs": 9},
                                                    "settings": {"max_nodes": 500000}},
                    rule=lambda d, s, n, x: {"status": "failed", "error": "mesh too fine to solve: 212,000 nodes, limit 175,000"}
                    if (s, n) == ("solve", 2) else {})
    rej = [r for d in run.decisions for r in (d.get("rejected") or [])]
    check("the second refine is refused with the reason, the first failure leaves the first result standing",
          len(st.of("n1", "solve")) == 2 and any("node limit" in " ".join(r["reasons"]) for r in rej)
          and run.controller.designs["n1"].node_floor == 500000 and run.results["n1"].status == "success",
          (len(st.of("n1", "solve")), rej))


def run_snaps(run):
    """The snapshots the controller sent in a run, from its call files."""
    out = []
    for d in run.decisions:
        c = d.get("controller")
        if c:
            out.append(json.loads(pathlib.Path(c["file"]).read_text())["snapshot"])
    return out


def offline(_):
    os.environ["MECH_LLM_LEDGER"] = tempfile.mkdtemp() + "/ledger.jsonl"
    os.environ.pop("MECH_LLM_PROFILE", None)
    os.environ.pop("MECH_LLM_VIEWS", None)
    work = pathlib.Path(tempfile.mkdtemp())
    holder = {}
    real = llm._send_anthropic, llm._send_openai
    llm._send_anthropic = llm._send_openai = lambda s, m, t, sd, sc: holder["brain"](s, m, t, sd, sc)
    try:
        pure_checks()
        campaign_checks(work, holder)
    finally:
        llm._send_anthropic, llm._send_openai = real
    return report()


# ---------------- run: real models ----------------
def cmd_run(a):
    """One execution campaign per case in llm and mixed modes: the controller scores against one brief's limits,
    so the goal "N designs meet every limit" only means something inside one brief. -n designs of a case are
    started together in that case's campaign. static and rules score nothing and run every case in one campaign."""
    cases = a.case
    if not cases:
        raise SystemExit("name at least one case")
    s2.need_levels()
    table = load_table(a.table)
    if a.profile:
        table["settings"]["profile"] = a.profile
    if a.goal:
        table["goal"]["feasible_designs"] = a.goal
    for stage in ("design", "setup", "solve"):
        n = getattr(a, f"parallel_{stage}")
        if n:
            table["parallel"][stage] = n
    if a.streams:                                   # one number for both settings that make a stream
        table["parallel"]["design"] = a.streams
        table["capacity"]["gpus"] = a.streams
    spending = json.loads(a.spending) if a.spending else SPEND
    stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
    base = pathlib.Path(a.workdir) if a.workdir else OUT / "jobs"
    groups = [[c] for c in cases] if a.mode in ("llm", "mixed") else [list(cases)]
    if len(groups) > 1:
        print(f"{a.mode} mode: {len(groups)} campaigns, one per case, each with the full spending budget {spending}")
    ok = True
    for group in groups:
        tag = group[0] if len(groups) > 1 else "all"
        ok = run_one(a, group, table, spending, stamp, base / stamp / tag, tag) and ok
    return report()


def run_one(a, cases, table, spending, stamp, workdir, tag):
    jobs, names = [], {}
    for cid in cases:
        for i in range(a.n):
            _, _, job = make_job(s2.CASES[cid], seed=12345 + 10 * i)
            jobs.append(job)
            names[job.design_id] = cid
    name = f"step9_{a.mode}_{tag}_{stamp}"
    print(f"\n=== campaign {name}: cases {cases}, {len(jobs)} design(s) ===")
    t0 = datetime.datetime.now()
    run = run_campaign_sync(jobs, mode=a.mode, workdir=workdir, table=table, name=name,
                            spending=spending if a.mode in ("llm", "mixed") or a.spending else None,
                            summary_path=str(OUT / f"{name}_summary.txt"), echo=True,
                            user_input=sys.stdin.isatty())
    secs = (datetime.datetime.now() - t0).total_seconds()
    for did, r in run.results.items():
        st = run.stages[did]
        print(f"  {names.get(did, 'variant'):28s} {did}  {r.status:9s} {run.dispositions[did]:10s} stage {r.stage:9s} "
              f"reason {str(r.reason):20s} launches {[(s.stage, s.status, s.fidelity) for s in st]}")
        if r.status == "success":
            m = r.metrics
            print(f"      {m.mass_g:.1f} g, {m.max_disp_mm:.4f} mm, SF {m.safety_factor:.2f}")
        elif r.error:
            print(f"      {r.error[:300]}")
    by = {}
    for d in run.decisions:
        by[d.get("decider", "rules")] = by.get(d.get("decider", "rules"), 0) + 1
    print(f"\ncampaign {name}: {run.end_reason} (AuCaM: {run.outcome.exit_reason}), {secs:.0f} s, "
          f"spent {run.outcome.spent}, cloud ${run.controller._spent()['usd']:.4f}, remaining {run.remaining}")
    print(f"decisions by decider {by}, controller calls {run.controller.n_calls}, fallbacks {run.fallbacks}")
    print(ledger.summary(run_id=name))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"run_{stamp}_{tag}.json"
    out.write_text(json.dumps({
        "mode": a.mode, "cases": cases, "table": table, "spending": spending, "seconds": secs,
        "end_reason": run.end_reason, "dispositions": run.dispositions, "remaining": run.remaining,
        "fallbacks": run.fallbacks, "decisions": run.decisions,
        "designs": {d: r.model_dump() for d, r in run.results.items()}}, indent=1, default=str))
    good = all(ResultRecord.model_validate_json(r.model_dump_json()) == r for r in run.results.values())
    check("every design has a valid result record", good)
    print("wrote", out, "; short log", pathlib.Path(workdir) / "events.txt", "; detailed log",
          pathlib.Path(workdir) / "decisions.txt")
    try:
        print("flowchart", run_flowchart.write_flowchart(workdir))
    except Exception as e:                      # a picture must never fail a run
        print("flowchart skipped:", repr(e))
    return good


# ---------------- threads: does CalculiX speed up? ----------------
def _last_success(recs, stage):
    ok = [r for r in recs if r.stage == stage and r.status == "success"]
    return ok[-1] if ok else None


def cmd_threads(a):
    os.environ["MECH_LLM_GPU_SOLVE"] = "0"        # this times CalculiX, not the GPU solve
    wd = pathlib.Path(a.workdir or OUT / "threads")
    if a.source:                                  # reuse a design an earlier run already built and set up
        src = pathlib.Path(a.source)
        try:
            job = JobSpec.model_validate_json((src / "job.json").read_text())
            recs = [StageRecord.model_validate_json(p.read_text()) for p in sorted((src / "stages").glob("*.json"))]
        except (OSError, ValueError) as e:
            raise SystemExit(f"cannot read a design folder at {src} (needs job.json and stages/*.json): {e}")
        label = f"{src.name} (reused from {src.parent})"
    else:
        if not a.case:
            raise SystemExit("give a CASE, or --source DESIGN_DIR to reuse a design a campaign already built")
        s2.need_levels()
        _, _, job = make_job(s2.CASES[a.case], seed=12345)
        table = load_table()
        table["settings"]["view"] = False
        # rules mode reruns a design that crashed (the Builder's script sometimes does), static mode would stop
        run = run_campaign_sync([job], mode="rules", workdir=wd, table=table, name=f"threads_{uuid.uuid4().hex[:6]}")
        recs = run.stages[job.design_id]
        if run.results[job.design_id].status != "success":
            raise SystemExit(f"the base run failed: {run.results[job.design_id].reason} "
                             f"{run.results[job.design_id].error}\nRun it again (the Builder is not repeatable) or "
                             f"pass --source DESIGN_DIR from an earlier campaign.")
        label = a.case
    d, p = _last_success(recs, "design"), _last_success(recs, "setup")
    if d is None or p is None or not p.choice:
        raise SystemExit("that design has no successful design launch and setup launch with a face choice")
    print(f"\n{label} at {a.fidelity}: one solve per thread count, same mesh settings")
    times = {}
    for n in (1, 4, 8):
        # timeout 900: a 200,000-node mesh needs about 300 s on one thread. The solver files go to a scratch folder,
        # so a reused run folder is only read.
        rec = solve_stage(job, RunSettings(view=False, fidelity=a.fidelity, solver_threads=n, timeout_s=900), wd,
                          d.try_dir, p.choice, setup_dir=str(wd / "scratch_setup"), view_path=None)
        solve_s = rec.seconds["simulate"]
        nodes = (rec.mesh or {}).get("n_nodes")
        if rec.status == "success":
            times[n] = solve_s
        print(f"  threads {n}: {rec.status:8s} {solve_s:7.1f} s, {nodes} nodes")
    if 1 in times and len(times) > 1:
        print("\nspeed-up against 1 thread, and the CPU time it costs (wall time x threads, what the budget charges):")
        for n, t in times.items():
            print(f"  threads {n}: {times[1] / t:4.2f}x faster, efficiency {times[1] / t / n:4.0%}, "
                  f"{t * n:6.0f} core-s ({t * n / times[1]:3.1f}x the CPU cost of 1 thread)")
        print("efficiency below about 70% means extra threads buy speed at a higher CPU cost per solve: with several "
              "solves queued, 1 thread each finishes more designs per core-hour; threads pay off when cores would "
              "otherwise sit idle. One run per count is noisy, repeat it before relying on the numbers.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("offline").set_defaults(fn=offline)
    p = sub.add_parser("run")
    p.add_argument("case", nargs="*", choices=list(s2.CASES))
    p.add_argument("-n", type=int, default=1)
    p.add_argument("--mode", choices=["static", "rules", "llm", "mixed"], default="llm")
    p.add_argument("--goal", type=int)
    p.add_argument("--spending", help='JSON, for example \'{"local_tokens": 600000, "gpu_hours": 2}\'')
    p.add_argument("--profile", choices=list(llm.config()["profiles"]))
    p.add_argument("--table", help="a value table JSON file (default: value_table.json)")
    p.add_argument("--streams", type=int, help="designs in CAD creation or setup at once (sets parallel.design and "
                                               "capacity.gpus; the local model needs OLLAMA_NUM_PARALLEL to match)")
    p.add_argument("--parallel-design", type=int)
    p.add_argument("--parallel-setup", type=int)
    p.add_argument("--parallel-solve", type=int)
    p.add_argument("--workdir")
    p.set_defaults(fn=cmd_run)
    q = sub.add_parser("threads")
    q.add_argument("case", nargs="?", choices=list(s2.CASES))
    q.add_argument("--source", help="a design folder of an earlier run, for example "
                   "runs/step9/jobs/1206_204842/all/b38b219c_v5: its design and face choice are reused")
    q.add_argument("--fidelity", choices=["coarse", "medium", "fine"], default="medium")
    q.add_argument("--workdir")
    q.set_defaults(fn=cmd_threads)
    args = ap.parse_args()
    sys.exit(args.fn(args))
