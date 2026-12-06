"""Step 6 checks. Run from the repo root.

  python step6_test.py offline                 real CAD, face lister and solver; faked model: stage joins, retry, cancel, failures
  python step6_test.py run CASE [CASE ...]     real models: job spec to result record for each test brief
  python step6_test.py run --all               every case in briefs.json (18; this takes a while)

run takes -n REPEATS, --profile P, --view, --setup-attempts N, --job-attempts N, --cancel-after SECONDS.
The limits check printed by run is test scaffolding. pipeline.py never compares a result to the limits.
offline needs gmsh and ccx, like the rest of the pipeline. Only the language model is faked, and the
solver is faked in the tests that need a failure or a repair that cannot be produced on demand.
"""
import argparse, ast, datetime, json, os, pathlib, sys, tempfile, threading

import ledger, llm
import step2_test as s2
from mesh_tool import MAX_NODES, mesh
from pipeline import geometry_fault, run_job
from schemas import JobSpec, ResultRecord
from step3_test import make_job
from step5_test import bad_sim, good_sim

OUT = pathlib.Path("runs/step6")
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"   {detail}"))


# ---------------- run: real models ----------------
def limits_check(job, r):
    """Which of the brief's limits the result meets. Printed for the reader, never used by the pipeline."""
    q, m = job.requirements, r.metrics
    return {"mass": m.mass_g <= q.max_mass_g, "disp": m.max_disp_mm <= q.max_disp_mm,
            "sf": m.safety_factor >= q.min_safety_factor}


def cmd_run(a):
    cases = list(s2.CASES) if a.all else a.case
    if not cases:
        raise SystemExit("name at least one case, or use --all")
    s2.need_levels()
    stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
    rows, valid = [], []
    for cid in cases:
        for i in range(a.n):
            _, _, job = make_job(s2.CASES[cid], seed=12345 + 10 * i)
            event = threading.Event()
            timer = threading.Timer(a.cancel_after, event.set) if a.cancel_after else None
            if timer:
                timer.start()
            with ledger.tags(run_id="step6"):
                r = run_job(job, workdir=OUT / "jobs", cancel=event, profile=a.profile,
                            setup_attempts=a.setup_attempts, job_attempts=a.job_attempts,
                            view=True if a.view else None)
            if timer:
                timer.cancel()
            try:
                ResultRecord.model_validate_json(r.model_dump_json())
                valid.append(True)
            except ValueError:
                valid.append(False)
            lim = limits_check(job, r) if r.status == "success" else None
            print(f"  {cid:36s} {job.design_id}  {r.status:9s} stage {r.stage:9s} reason {str(r.reason):22s} "
                  f"designs {r.job_attempts}  builder attempts {r.attempts}  support {r.support_faces} "
                  f"load {r.load_faces}\n      seconds {r.seconds}")
            if r.status == "success":
                m = r.metrics
                print(f"      {m.mass_g:.1f} g, {m.max_disp_mm:.4f} mm, SF {m.safety_factor:.2f}; "
                      f"limits met: {lim}; view: {r.view_path}")
            elif r.error:
                print(f"      {r.error[:300]}")
            if r.status == "cancelled":
                print(f"      resume with start_at={r.resume_at!r}")
            rows.append({"case": cid, "limits_met": lim, **r.model_dump()})
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / f"run_{stamp}.json").write_text(json.dumps(rows, indent=1))
    by = lambda key: {v: [str(x[key]) for x in rows].count(v) for v in sorted({str(x[key]) for x in rows})}
    print("\nstatus:", by("status"), "\nstage:", by("stage"), "\nreason:", by("reason"))
    print(ledger.summary(run_id="step6"))
    check("every run returned a valid result record", all(valid) and len(valid) == len(rows))
    check("every failure has a stage, reason and error",
          all(x["reason"] and x["error"] for x in rows if x["status"] == "failed"))
    print("wrote", OUT / f"run_{stamp}.json")
    return report()


# ---------------- offline ----------------
SCRIPT = ('import cadquery as cq\n'
          'result = (cq.Workplane("XY").box(60, 30, 10).faces(">Z").workplane()'
          '.pushPoints([(-20, 0), (20, 0)]).hole(6.5))\n')
NO_HOLES = 'import cadquery as cq\nresult = cq.Workplane("XY").box(60, 30, 10)\n'


def reply_for(text):
    return "```python\n" + text + "\n```"


def setup_answer(prompt, swap=False):
    """Reads the real face table out of the setup prompt: the hole at x < 0 is the support, the
    hole at x > 0 carries the load (swapped if swap). With no cylinder in the table it reports
    the interface missing."""
    cyl = []
    for line in prompt.splitlines():
        if line.startswith("face ") and ": Cylinder," in line:
            n = int(line.split(":")[0].split()[1])
            centre = ast.literal_eval(line.split("center ")[1].split("]")[0] + "]")
            cyl.append((n, centre[0]))

    def group(faces):
        return {"faces": faces, "face_type": "Cylinder", "diameter_mm": 6.5}
    sup, load = [n for n, x in cyl if x < 0], [n for n, x in cyl if x > 0]
    if swap:
        sup, load = load, sup
    return json.dumps({"support": group(sup), "load": group(load),
                       "missing": [] if cyl else ["bolt holes"], "note": "test"})


def jobs_equal(path, job):
    return JobSpec.model_validate_json(path.read_text()) == job


def offline(_):
    os.environ["MECH_LLM_LEDGER"] = tempfile.mkdtemp() + "/ledger.jsonl"
    os.environ.pop("MECH_LLM_PROFILE", None)
    work = pathlib.Path(tempfile.mkdtemp())
    queue = {"builder": [], "setup": []}
    log, seen = [], []

    def fake(s, messages, temperature, seed, schema):
        log.append(s["role"])
        seen.append((s["role"], [dict(m) for m in messages]))
        item = queue[s["role"]].pop(0)
        text, finish = item if isinstance(item, tuple) else (item, "stop")
        if s["role"] == "setup" and text in ("ANSWER", "SWAP"):
            text = setup_answer(messages[1]["content"], swap=text == "SWAP")
        return llm.Reply(text, s["backend"], s["model"], 100, 50, 0, 0, finish)
    real = llm._send_anthropic, llm._send_openai
    llm._send_anthropic = llm._send_openai = fake

    case = s2.CASES["wall_bracket.full.tight"]
    calls = []

    def sim(results):
        """A fake solver: one result function per call (the last repeats), or the real solver if None."""
        if results is None:
            return None
        results = results if isinstance(results, list) else [results]

        def f(*args, **kw):
            calls.append(args)
            return results[min(len(calls), len(results)) - 1](*args, **kw)
        return f

    def go(builder, setup=("ANSWER",), result=good_sim, tag="j", **kw):
        queue["builder"][:] = builder
        queue["setup"][:] = list(setup)
        log.clear()
        seen.clear()
        calls.clear()
        _, _, job = make_job(case, design_id=tag, seed=1)
        fake_sim = sim(result)
        if fake_sim is not None:
            kw["simulate"] = fake_sim
        return job, run_job(job, workdir=work, **kw)

    print("success path, real face lister and solver")
    job, r = go([reply_for(SCRIPT)], result=None, tag="real1")
    check("job spec to success record", r.status == "success" and r.stage == "results" and r.reason is None, r)
    check("order is builder, then setup", log == ["builder", "setup"], log)
    check("record holds faces, real metrics and the step file",
          r.support_faces and r.load_faces and 30 < r.metrics.mass_g < 60 and r.metrics.max_disp_mm > 0
          and r.metrics.safety_factor > 0 and r.step_path and pathlib.Path(r.step_path).exists(), r)
    check("the real mesh and solve are in the ledger under this design",
          all(ledger.rows(design_id="real1", role=x) for x in ("cad", "mesh", "solve")))
    check("cost has tokens and CPU time", r.cost.local_tokens == 300 and r.cost.cpu_core_s > 0, r.cost)
    check("timing: every stage and the total are recorded",
          set(r.seconds) == {"design", "setup", "simulate", "total"} and r.seconds["design"] > 0
          and r.seconds["simulate"] > 0 and r.seconds["total"] >= r.seconds["design"] + r.seconds["simulate"],
          r.seconds)
    d = work / "real1"
    check("job.json and result.json are written and round-trip",
          jobs_equal(d / "job.json", job) and ResultRecord.model_validate_json((d / "result.json").read_text()) == r)
    job2, r2 = go([reply_for(SCRIPT)], result=None, tag="real1")
    check("running the same design_id again adds to the ledger total", r2.cost.local_tokens == 600
          and r2.cost.cpu_core_s > r.cost.cpu_core_s, (r.cost, r2.cost))
    check("a second run gets its own try folder", (d / "try2").exists() and r2.job_attempts == 1)

    print("mesh size guard, real mesher")
    m = mesh(r.step_path, work / "guard.msh", max_nodes=100)
    msg = m["problems"][0] if m["problems"] else ""
    check("a mesh over the node limit fails before the solve",
          not m["ok"] and msg.startswith("mesh too fine to solve") and m["n_nodes"] > 100, m)
    check("the message gives the node count, the shortest edge, where it is and what to do",
          f"{m['n_nodes']:,} nodes" in msg and f"{m['shortest_edge_mm']:.2f} mm near x=" in msg
          and "at least 2 mm long" in msg, msg)
    check("the shortest edge's position is in the mesh result",
          len(m["shortest_edge_at_mm"]) == 3 and all(isinstance(v, float) for v in m["shortest_edge_at_mm"]), m)
    check("no limit means no check", mesh(r.step_path, work / "guard2.msh", max_nodes=None)["ok"])
    check("the default limit passes the normal test part",
          mesh(r.step_path, work / "guard3.msh")["ok"] and MAX_NODES == 500_000)
    too_fine = {"status": "failed", "reason": "simulation", "stage": "mesh", "error": msg}
    check("a mesh that is too fine counts as a design fault, so the Builder gets a retry",
          geometry_fault(too_fine) and "timeout" not in msg)

    print("stage joins, fake solver")
    job, r = go([reply_for(SCRIPT)], tag="ok1")
    a = calls[0]
    check("simulation gets the CAD volume, the job's load and material",
          r.status == "success" and a[1] > 0 and a[4] == job.requirements.load
          and a[5] == job.requirements.material, a)

    print("view path")
    import visualize
    real_render = visualize.render_record
    visualize.render_record = lambda path: {"ok": True}
    _, r = go([reply_for(SCRIPT)], tag="view1", view=True)
    check("picture path is carried into the record",
          r.status == "success" and r.view_path and r.view_path.endswith("view.png"), r.view_path)
    visualize.render_record = lambda path: {"ok": False, "error": "no display"}
    _, r = go([reply_for(SCRIPT)], tag="view2", view=True)
    check("a failed drawing does not change the result", r.status == "success" and r.view_path is None, r)
    visualize.render_record = real_render

    print("failures are structured records")
    bad = "import cadquery as cq\nresult = cq.Workplane(\n"
    _, r = go([reply_for(bad)] * 2, tag="f1")
    check("Builder never produces a part", (r.status, r.stage) == ("failed", "design") and r.error
          and r.reason and r.attempts == 2 and not calls and log == ["builder", "builder"], r)
    _, r = go([("", "length")] * 2, tag="f2")
    check("Builder cut off at the context limit is labelled", r.reason == "builder_length", r)
    _, r = go([reply_for(SCRIPT)], setup=["x", "x", "x"], tag="f3")
    check("a confused setup agent is not retried with a new design",
          (r.status, r.stage, r.reason) == ("failed", "setup", "invalid_choice") and not calls
          and log.count("builder") == 1 and r.job_attempts == 1, (r, log))
    _, r = go([reply_for(SCRIPT)], result=bad_sim("inp", "60% of the load area touches the supports"),
              setup=["ANSWER"] * 2, tag="f4")
    check("a failed solve that is not the geometry is not retried with a new design",
          (r.status, r.stage, r.reason) == ("failed", "inp", "repeated_choice") and log.count("builder") == 1, (r, log))
    _, r = go([reply_for(SCRIPT)], tag="f5", list_faces=lambda _: 1 / 0, job_attempts=1)
    check("an exception becomes a failed record", (r.status, r.reason) == ("failed", "exception")
          and "ZeroDivisionError" in r.error and r.stage == "setup", r)
    check("failed record is written", (work / "f5" / "result.json").exists())

    print("retry: the failure goes back to the Builder")
    _, r = go([reply_for(NO_HOLES), reply_for(SCRIPT)], setup=["ANSWER"] * 3, tag="r1")
    check("missing interface: second design succeeds", r.status == "success" and r.job_attempts == 2
          and log == ["builder", "setup", "setup", "builder", "setup"], (r, log))
    prompt = next(m for role, m in seen if role == "builder")[1]["content"]
    second = [m for role, m in seen if role == "builder"][1][1]["content"]
    check("the retry prompt carries the previous script and the reason",
          "box(60, 30, 10)" in second and "interface not found" in second and "Change the geometry" in second
          and prompt != second, second[-400:])
    check("the retry has its own try folder", "try2" in r.step_path and (work / "r1" / "try1").exists(), r.step_path)
    check("cost covers both designs", r.cost.local_tokens == 5 * 150, r.cost)
    _, r = go([reply_for(NO_HOLES)], setup=["ANSWER"] * 2, tag="r2", job_attempts=1)
    check("job_attempts=1 turns the retry off", (r.status, r.reason) == ("failed", "interface_missing")
          and log.count("builder") == 1, (r, log))
    _, r = go([reply_for(NO_HOLES)] * 2, setup=["ANSWER"] * 4, tag="r3")
    check("a second failure ends the job", (r.status, r.reason, r.job_attempts) == ("failed", "interface_missing", 2), r)
    _, r = go([reply_for(SCRIPT), reply_for(SCRIPT)], tag="r4",
              result=[bad_sim("mesh", "3 inverted elements"), good_sim], setup=["ANSWER"] * 2)
    check("a mesh failure sends the Builder back, and the second design is solved",
          r.status == "success" and r.job_attempts == 2 and len(calls) == 2
          and "inverted" in [m for role, m in seen if role == "builder"][1][1]["content"], (r, log))
    _, r = go([reply_for(SCRIPT)], result=bad_sim("mesh", "3 inverted elements"), tag="r5", job_attempts=1)
    check("mesh failure keeps its stage and reason when not retried",
          (r.status, r.stage, r.reason) == ("failed", "mesh", "simulation") and "inverted" in r.error, r)
    _, r = go([reply_for(SCRIPT)], result=bad_sim("solve", "timeout after 300s"), tag="r6")
    check("a solver timeout is not retried", r.reason == "simulation" and log.count("builder") == 1, (r, log))

    print("cancel")
    ev = threading.Event()
    ev.set()
    _, r = go([], tag="c1", cancel=ev)
    check("cancelled before design: no model call, resume at design", r.status == "cancelled"
          and r.stage == "design" and not log and r.reason == "cancelled" and r.resume_at == "design", (r, log))

    class Later:
        """Returns a reason after `n` quiet checks."""
        def __init__(self, n):
            self.n = n

        def __call__(self):
            self.n -= 1
            return "stop requested" if self.n < 0 else None
    _, r = go([reply_for(SCRIPT)], tag="c2", cancel=Later(1))
    check("cancelled between design and setup: no setup call, resume at design",
          r.status == "cancelled" and r.stage == "setup" and r.resume_at == "design" and log == ["builder"]
          and r.attempts == 1 and r.step_path and "stop requested" in r.error, (r, log))
    _, r = go([reply_for(SCRIPT)], tag="c3", cancel=Later(2))
    check("cancelled before the simulation: setup answered, nothing solved, resume at setup",
          r.status == "cancelled" and r.stage == "simulate" and r.resume_at == "setup"
          and log == ["builder", "setup"] and not calls, (r, log))
    check("a cancelled record keeps the cost already spent", r.cost.local_tokens == 300, r.cost)

    print("go back one stage after a cancel")
    _, r = go([], setup=["ANSWER"], tag="c3", start_at="setup")
    check("start_at='setup' redoes setup on the saved design, with no Builder call",
          r.status == "success" and log == ["setup"] and r.job_attempts == 1 and "try1" in r.step_path, (r, log))
    check("the earlier setup is kept, the redo goes to its own folder",
          (work / "c3" / "try1" / "setup").exists() and (work / "c3" / "try1" / "setup_2").exists())
    check("cost covers the cancelled run and the redo", r.cost.local_tokens == 450, r.cost)
    _, r = go([reply_for(SCRIPT)], tag="c2", start_at="design")
    check("start_at='design' makes a new design in a new try folder", r.status == "success"
          and "try2" in r.step_path and log == ["builder", "setup"], (r, log))
    _, r = go([], tag="never_ran", start_at="setup")
    check("start_at='setup' with no saved design is a structured failure",
          (r.status, r.reason) == ("failed", "no_design") and not log, r)
    _, r = go([], tag="bad_start", start_at="middle")
    check("an unknown start_at is a failed record, not a crash", (r.status, r.reason) == ("failed", "exception"), r)

    _, r = go([reply_for(SCRIPT)], setup=["ANSWER", "ANSWER"], tag="c4", cancel=Later(2),
              result=bad_sim("inp", "60% of the load area touches the supports"))
    check("a cancel does not need an event object", r.status == "cancelled", r)
    n = {"k": 0}

    def after_three():
        n["k"] += 1
        return n["k"] > 3
    _, r = go([reply_for(SCRIPT)], setup=["ANSWER", "SWAP"], tag="c5", cancel=after_three,
              result=bad_sim("inp", "60% of the load area touches the supports"))
    check("cancel between repair attempts stops before the next solve",
          r.status == "cancelled" and r.stage == "simulate" and len(calls) == 1, (r, len(calls)))
    check("a cancelled record validates", ResultRecord.model_validate_json(r.model_dump_json()) == r)

    llm._send_anthropic, llm._send_openai = real
    return report()


def report():
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("offline").set_defaults(fn=offline)
    p = sub.add_parser("run")
    p.add_argument("case", nargs="*", choices=list(s2.CASES))
    p.add_argument("--all", action="store_true")
    p.add_argument("-n", type=int, default=1)
    p.add_argument("--profile", choices=list(llm.config()["profiles"]))
    p.add_argument("--view", action="store_true", help="draw setup/view.png for every job")
    p.add_argument("--setup-attempts", type=int, default=3)
    p.add_argument("--job-attempts", type=int, default=2, help="designs per job, retries included")
    p.add_argument("--cancel-after", type=float, help="set the cancel flag after this many seconds")
    p.set_defaults(fn=cmd_run)
    args = ap.parse_args()
    sys.exit(args.fn(args))
