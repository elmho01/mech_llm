"""Step 10 checks: the planner (planner.py) and its place in the campaign. Run from the repo root.

  python step10_test.py offline                 scripted models and stage functions (no CAD, mesher or solver).
                                                Needs aucam installed, like step9_test.py.
  python step10_test.py criteria CASE ...       real intake call on test requests, checked against the hidden spec
  python step10_test.py criteria --all          every case, then requests that must abort
  python step10_test.py plan CASE [-n 4]        real intake and planner calls; prints the plan, builds nothing
  python step10_test.py run "REQUEST"           your request: plan, approval, then a campaign
  python step10_test.py run --prompt            the same, but you type or paste the request when asked
  python step10_test.py run --case CASE         the same for a test request; face choices are scored on its key

run takes --active (ask about assumed values), --yes (no approval), -n designs, --mode static|rules|llm|mixed,
--goal N, --spending JSON, --profile P, --table PATH, --workdir DIR. The cloud models need ANTHROPIC_API_KEY.
Planner calls before the campaign are logged as run <name>_plan; those during it count toward its spending cap.
"""
import argparse, datetime, json, os, pathlib, select, sys, tempfile, threading, time, uuid

import ledger, llm
import planner as P
import run_flowchart
import step2_test as s2
from exec_campaign import load_table, run_campaign_sync
from schemas import BriefFields, Requirements
from setup_agent import user_prompt
from stages import read_faces
from step3_test import tagged_brief
from step5_test import score_choice
from step7_test import check, report
from step9_test import SPEND as TEST_SPEND, Stages

OUT = pathlib.Path("runs/step10")
SPEND = {"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}          # the author's per-campaign cap
CASE = "wall_bracket.full.tight"

ABORT_REQUESTS = [
    "A 6061 aluminum bracket that bolts to a wall and carries a 2 kg motor. Its first natural frequency must be "
    "above 100 Hz.",
    "A titanium lug that holds a 500 N pull and survives one million load cycles.",
]


def request_for(case_id):
    """A test case as a user would send it. The family frame is part of it: the hidden positions are written in it."""
    case = s2.CASES[case_id]
    return s2.FAM[case["family"]]["frame"] + "\n\n" + s2.render(case)


# ---------------- scripted models ----------------
def criteria_reply(assumed=(), **override):
    brief = tagged_brief(s2.CASES[CASE])
    for k in BriefFields.model_fields:
        brief[k]["source"] = "assumed" if k in assumed else "stated"
    return {**brief, "frame": s2.FAM[s2.CASES[CASE]["family"]]["frame"],
            "support_dofs": {"value": [1, 2, 3], "source": "assumed"}, "unsupported": [], **override}


def design(intent):
    return {"intent": intent, "prompt": f"Build it as: {intent}.", "setup_prompt": f"Notes for {intent}.",
            "param_ranges": [{"name": "wall_t", "min": 4, "max": 10}], "parent_ids": []}


def designs(*intents):
    return {"designs": [design(x) for x in intents]}


class Model:
    """Scripted replies by role. Each role is a function of the messages; it returns a dict, a text or an
    exception to raise."""

    def __init__(self, intake=None, planner=None, controller=None):
        self.roles = {"intake": intake, "planner": planner, "controller": controller}
        self.seen, self.lock = [], threading.Lock()

    def __call__(self, s, messages, temperature, seed, schema):
        role = s["role"]
        with self.lock:
            self.seen.append((role, [m["content"] for m in messages]))
        if self.roles.get(role) is None:
            raise AssertionError(f"an unexpected model call for role {role!r}")
        out = self.roles[role](messages)
        if isinstance(out, BaseException):
            raise out
        return llm.Reply(out if isinstance(out, str) else json.dumps(out), s["backend"], s["model"], 1000, 200, 0, 0,
                         "stop")

    def of(self, role):
        return [m for r, m in self.seen if r == role]


def script(*replies):
    """The replies in order; the last one repeats."""
    left = list(replies)
    return lambda messages: left.pop(0) if len(left) > 1 else left[0]


def typed(*lines):
    """A scripted input(): the lines in order, then end of input. asked keeps the prompts."""
    left, asked = list(lines), []

    def ask(prompt):
        asked.append(prompt)
        if not left:
            raise EOFError
        return left.pop(0)
    ask.asked = asked
    return ask


# ---------------- offline: the planner alone ----------------
def planner_checks(holder):
    request = request_for(CASE)
    quiet = lambda text: None

    def model(**roles):
        holder["model"] = Model(**roles)
        return holder["model"]

    print("call 1: criteria")
    m = model(intake=script(criteria_reply()))
    c = P.understand(request)
    hidden = tagged_brief(s2.CASES[CASE])
    check("the criteria hold the request's values, the frame and the fixed directions",
          all(c.value(k) == hidden[k]["value"] for k in hidden) and c.support_dofs.value == [1, 2, 3]
          and c.brief.frame == s2.FAM["wall_bracket"]["frame"] and c.brief.request == request.strip(), c.as_dict())
    check("the intake model gets the request and nothing else",
          m.of("intake")[0][1] == "Request:\n" + request.strip(), m.of("intake")[0][1])
    check("assumed values are listed, the fixed directions among them", c.assumed() == ["support_dofs"], c.assumed())

    m = model(intake=script(criteria_reply(unsupported=["natural frequency"], load={"value": [0, 0, 0],
                                                                                   "source": "assumed"})))
    try:
        P.understand(request)
        check("a need that cannot be tested raises Unsupported", False)
    except P.Unsupported as e:
        check("a need that cannot be tested raises Unsupported, even with other fields unusable, with one call",
              e.items == ["natural frequency"] and len(m.of("intake")) == 1, e.items)

    bad = criteria_reply(support_dofs={"value": [], "source": "assumed"})
    m = model(intake=script(bad, criteria_reply()))
    P.understand(request)
    check("a rejected answer gets one correction round that names the problem",
          len(m.of("intake")) == 2 and "support_dofs" in m.of("intake")[1][-1], m.of("intake")[-1][-1])
    model(intake=script("no idea"))
    try:
        P.understand(request)
        check("two unusable answers raise PlannerError", False)
    except P.PlannerError:
        check("two unusable answers raise PlannerError", True)

    print("call 2: designs and job specs")
    m = model(intake=script(criteria_reply()), planner=script(designs("ribbed web", "truss web", "solid wedge")))
    c = P.understand(request)
    jobs = P.jobs_from(c, P.plan(c, 3))
    check("one job per design, each with its own instructions",
          [j.intent for j in jobs] == ["ribbed web", "truss web", "solid wedge"]
          and jobs[1].setup_prompt == "Notes for truss web.", [j.intent for j in jobs])
    check("code copies the same criteria into every job",
          all(j.requirements == Requirements.from_brief(c.brief) and j.support_dofs == [1, 2, 3] for j in jobs))
    check("round 1, seeds 12345, 12355, 12365, no parents",
          [j.seed for j in jobs] == [12345, 12355, 12365] and all(j.round == 1 and j.parent_ids == [] for j in jobs))
    check("the CAD model gets the intent and the CAD prompt",
          "truss web" in jobs[1].builder_prompt() and "Build it as: truss web." in jobs[1].builder_prompt())
    faces = [{"face": 1, "type": "Plane", "area_mm2": 1.0, "center_mm": [0, 0, 0], "extent_mm": [0, 1, 1]}]
    with_notes = user_prompt(jobs[1], faces)
    without = user_prompt(jobs[1].model_copy(update={"setup_prompt": ""}), faces)
    check("the setup model gets the design idea and the planner's notes, with the requirements winning",
          "truss web" in with_notes and "Notes for truss web." in with_notes and "requirements win" in with_notes)
    check("a job without setup notes gets the setup prompt it had before",
          "Design idea" not in without and "planner" not in without and "Face table:" in without, without)

    m = model(intake=script(criteria_reply()), planner=script(designs("a", "A"), designs("a", "b")))
    items = P.plan(P.understand(request), 2)
    check("two designs with the same idea are sent back once", [x.intent for x in items] == ["a", "b"]
          and len(m.of("planner")) == 2)
    m = model(intake=script(criteria_reply()), planner=script(designs("only one"), designs("a", "b")))
    P.plan(P.understand(request), 2)
    check("the wrong number of designs is sent back", len(m.of("planner")) == 2)

    print("approval and questions")
    m = model(intake=script(criteria_reply()), planner=script(designs("a", "b")))
    ask = typed("")
    out = P.prepare(request, 2, ask=ask, say=quiet)
    check("Enter approves the plan", out is not None and len(out[1]) == 2 and len(ask.asked) == 1)
    check("q aborts", P.prepare(request, 2, ask=typed("q"), say=quiet) is None)
    check("end of input at approval aborts", P.prepare(request, 2, ask=typed(), say=quiet) is None)
    m = model(intake=script(criteria_reply()), planner=script(designs("a", "b")))
    out = P.prepare(request, 2, ask=typed("make them flatter", ""), say=quiet)
    check("a typed change redoes the criteria and the designs with it, then asks again",
          out is not None and len(m.of("intake")) == 2 and len(m.of("planner")) == 2
          and "make them flatter" in m.of("intake")[1][1] and "make them flatter" in m.of("planner")[1][1])
    shown = []
    model(intake=script(criteria_reply(assumed=("max_mass_g",))), planner=script(designs("a", "b")))
    P.prepare(request, 2, ask=typed("q"), say=shown.append)
    check("the plan shown marks assumed values and has no design list",
          "maximum mass (g) *" in shown[0] and "material:" in shown[0] and "1. [" not in shown[0],
          shown[:1])
    never = typed()
    check("without approval nothing is asked",
          P.prepare(request, 2, approve=False, ask=never, say=quiet) is not None and not never.asked)

    m = model(intake=script(criteria_reply(assumed=("max_mass_g",))), planner=script(designs("a", "b")))
    ask = typed("200", "")
    P.prepare(request, 2, active=True, approve=False, ask=ask, say=quiet)
    second = m.of("intake")[1][1] if len(m.of("intake")) == 2 else ""
    check("active mode asks about each assumed value and redoes the criteria with the answers",
          len(ask.asked) == 2 and "maximum mass (g): 200" in second and "last round" in second, second[-300:])
    m = model(intake=script(criteria_reply(assumed=("max_mass_g",))), planner=script(designs("a", "b")))
    P.prepare(request, 2, active=True, approve=False, ask=typed("", ""), say=quiet)
    check("accepting every value makes no second call", len(m.of("intake")) == 1)
    m = model(intake=script(criteria_reply(unsupported=["torque"])))
    try:
        P.prepare(request, 2, ask=typed(""), say=quiet)
        check("an untestable request aborts before any design is planned", False)
    except P.Unsupported:
        check("an untestable request aborts before any design is planned", not m.of("planner"))


# ---------------- offline: fresh variants in a campaign ----------------
def campaign_checks(work, holder):
    request = request_for(CASE)

    def controller(advice="try a truss"):
        """Keep every solve; ask for a fresh variant whenever it is offered at an idle decision, until one exists."""
        def fn(messages):
            s = json.loads(messages[1]["content"].split("\n", 1)[1])
            if s["decision_point"] == "start":
                return {"defaults": {}}
            if s["decision_point"] == "solve":
                return {"actions": [{"action": "keep", "design_id": s["focus"]["design_id"]}]}
            if s["decision_point"] == "idle" and "fresh" in s["legal"]["launch_variant"] and len(s["designs"]) < 3:
                return {"actions": [{"action": "launch_variant", "mode": "fresh", "advice": advice, "why": "idle"}]}
            return {"actions": []}
        return fn

    def go(planner_reply, plan_timeout=20.0):
        first = {"done": False}

        def plan_role(messages):
            if not first["done"]:                          # the initial plan, before the campaign
                first["done"] = True
                return designs("ribbed web", "solid wedge")
            return planner_reply(messages)
        holder["model"] = model = Model(intake=script(criteria_reply()), planner=plan_role, controller=controller())
        criteria, jobs = P.prepare(request, 2, approve=False)
        stages = Stages(tempfile.mkdtemp(dir=work))
        t = load_table()
        t["settings"]["view"] = False
        t["goal"]["feasible_designs"] = 9
        t["controller"] = {**t["controller"], "plan_timeout_s": plan_timeout, "llm_control": False}
        run = run_campaign_sync(jobs, mode="llm", workdir=tempfile.mkdtemp(dir=work), table=t,
                                name=f"s10_{uuid.uuid4().hex[:6]}", policy_interval_s=0.2, idle_exit_s=60,
                                spending=TEST_SPEND, variant_planner=P.variant_planner(criteria),
                                fns={"design": stages.design, "setup": stages.setup, "solve": stages.solve})
        return run, stages, model, jobs

    print("campaign: the planner writes a fresh variant")

    def slow_truss(messages):
        time.sleep(1.5)                                   # the campaign has nothing else to do and must wait
        return designs("open truss")
    run, st, model, jobs = go(slow_truss)
    new = [d for d in run.controller.designs if d not in {j.design_id for j in jobs}]
    check("one variant was added, after a planner answer that took longer than the other work",
          len(new) == 1 and run.results[new[0]].status == "success", (new, run.end_reason))
    v = run.controller.designs[new[0]].job if new else jobs[0]
    check("it has the planner's idea and notes, the same requirements and fixed directions, and a new seed",
          v.intent == "open truss" and v.setup_prompt == "Notes for open truss."
          and v.requirements == jobs[0].requirements and v.support_dofs == jobs[0].support_dofs
          and v.seed not in {j.seed for j in jobs} and v.parent_ids == [])
    check("no hint on the variant's first design launch: the advice went to the planner",
          bool(new) and st.of(new[0], "design")[0][4] is None)
    asked = model.of("planner")[-1][1]
    check("the planner saw the earlier ideas and the controller's advice",
          "ribbed web" in asked and "solid wedge" in asked and "try a truss" in asked, asked)
    history = run.controller._history()          # the idle call can come before the solves, so check it at the end
    check("the history the planner reads gives each solved design's results against the limits",
          all(any("limit" in line for line in h.get("results", [])) for h in history), history)
    rows = ledger.rows(run_id=run.controller.campaign_name, role="planner", kind="llm")
    check("the variant's planner call is charged to the campaign; the initial plan is not",
          len(rows) == 1 and rows[0]["usd"] > 0, len(rows))

    print("campaign: a planner that fails or is late adds nothing")
    run, st, model, jobs = go(lambda messages: RuntimeError("boom"))
    check("no variant, the campaign ends, and fresh variants are refused after 3 failures in a row",
          len(run.results) == 2 and run.end_reason == "no_further_work" and len(model.of("planner")) == 1 + 3,
          (len(run.results), run.end_reason, len(model.of("planner"))))
    events = (run.controller.workdir / "events.txt").read_text()
    check("the failure is logged", "no variant added" in events and "boom" in events, events[-500:])

    def late(messages):
        time.sleep(3.0)
        return designs("too late")
    run, st, model, jobs = go(late, plan_timeout=1.0)
    check("a late answer adds no variant", len(run.results) == 2 and run.end_reason == "no_further_work",
          (len(run.results), run.end_reason))


def offline(_):
    os.environ["MECH_LLM_LEDGER"] = tempfile.mkdtemp() + "/ledger.jsonl"
    os.environ.pop("MECH_LLM_PROFILE", None)
    os.environ.pop("MECH_LLM_VIEWS", None)
    s2.need_levels()
    work = pathlib.Path(tempfile.mkdtemp())
    holder = {}
    real = llm._send_anthropic, llm._send_openai
    llm._send_anthropic = llm._send_openai = lambda s, m, t, sd, sc: holder["model"](s, m, t, sd, sc)
    try:
        planner_checks(holder)
        campaign_checks(work, holder)
    finally:
        llm._send_anthropic, llm._send_openai = real
    return report()


# ---------------- real models ----------------
def cmd_criteria(a):
    s2.need_levels()
    cases = list(s2.CASES) if a.all else a.case
    if not cases:
        raise SystemExit("name at least one case, or use --all")
    with ledger.tags(run_id="step10-criteria"):
        for cid in cases:
            case = s2.CASES[cid]
            try:
                c = P.understand(request_for(cid), profile=a.profile)
            except (P.Unsupported, P.PlannerError) as e:
                check(f"{cid}: criteria", False, e)
                continue
            failures, compare = s2.check_brief(case, c.brief.model_dump(include=set(BriefFields.model_fields)))
            if sorted(s2.FAM[case["family"]]["support_dofs"]) != c.support_dofs.value:
                failures.append(f"support_dofs {c.support_dofs.value}")
            check(f"{cid}: tags and stated values as Step 2 expects, fixed directions match", not failures, failures)
            if a.show:
                print(json.dumps({"vs_hidden": compare}, indent=2))
        if a.all:
            for text in ABORT_REQUESTS:
                try:
                    P.understand(text, profile=a.profile)
                    check(f"aborts: {text[:60]}...", False, "no abort")
                except P.Unsupported as e:
                    check(f"aborts: {text[:60]}...", True)
                    print("      ", "; ".join(e.items))
                except P.PlannerError as e:
                    check(f"aborts: {text[:60]}...", False, e)
    print(ledger.summary(run_id="step10-criteria"))
    return report()


def cmd_plan(a):
    s2.need_levels()
    with ledger.tags(run_id="step10-plan"):
        try:
            criteria, jobs = P.prepare(request_for(a.case), a.n, approve=False, profile=a.profile)
        except (P.Unsupported, P.PlannerError) as e:
            raise SystemExit(str(e))
    print(P.describe(criteria))
    print(ledger.summary(run_id="step10-plan"))
    return 0


def score_faces(family, run):
    """Each setup choice against the test family's face key (temporary test scaffolding)."""
    print("\nface choices against the answer key:")
    for did, records in run.stages.items():
        step = None
        for r in records:
            if r.stage == "design" and r.status == "success":
                step = r.step_path
            if r.stage == "setup" and r.status == "success" and step:
                faces = read_faces(step)
                if not faces:
                    print(f"  {did}: no face table")
                    continue
                s = score_choice(family, faces, r.choice)
                word = {True: "exact", False: "differs", None: "key does not resolve on this part"}[s["both_exact"]]
                print(f"  {did} setup {r.launch_no}: {word}; support {s['support']['got']} (key {s['support']['key']}), "
                      f"load {s['load']['got']} (key {s['load']['key']})")


def _more_waiting():
    """True when more input is already there: the rest of a paste."""
    try:
        return bool(select.select([sys.stdin], [], [], 0.2)[0])
    except (OSError, ValueError):
        return False


def ask_request(ask=input, more_waiting=_more_waiting):
    """The request typed or pasted at the terminal. Enter on an empty line sends it (a blank line inside
    a paste is kept); a line saying END sends it too."""
    print("Type or paste your design request, then press Enter on an empty line to send it.")
    lines = []
    while True:
        try:
            line = ask()
        except EOFError:
            break
        if line.strip().upper() == "END":
            break
        if not line.strip() and any(lines) and not more_waiting():
            break
        lines.append(line)
    request = "\n".join(lines).strip()
    if request:
        print("Request received. Asking the cloud model for the plan...")
    return request


def cmd_run(a):
    if sum(map(bool, (a.request, a.case, a.prompt))) > 1:
        raise SystemExit("give only one of: a request in quotes, --case CASE, --prompt")
    if not a.request and not a.case:                  # --prompt, or nothing given
        a.request = ask_request()
        if not a.request:
            raise SystemExit("no request typed, nothing launched")
    if a.case:
        s2.need_levels()
    request = a.request or request_for(a.case)
    stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
    name = f"step10_{a.mode}_{stamp}"
    try:
        with ledger.tags(run_id=f"{name}_plan"):
            out = P.prepare(request, a.n, active=a.active, approve=not a.yes, profile=a.profile)
    except P.Unsupported as e:
        print("\nAborted: the request needs a test this system cannot run:")
        for item in e.items:
            print("  -", item)
        return 2
    except P.PlannerError as e:
        raise SystemExit(str(e))
    if out is None:
        print("aborted, nothing launched")
        return 0
    criteria, jobs = out

    workdir = pathlib.Path(a.workdir) if a.workdir else OUT / "jobs" / stamp
    workdir.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (workdir / "plan.json").write_text(json.dumps(
        {"request": request, "criteria": criteria.as_dict(), "jobs": [j.model_dump(mode="json") for j in jobs]}, indent=1))
    table = load_table(a.table)
    if a.profile:
        table["settings"]["profile"] = a.profile
    if a.goal:
        table["goal"]["feasible_designs"] = a.goal
    llm_mode = a.mode in ("llm", "mixed")
    spending = json.loads(a.spending) if a.spending else (SPEND if llm_mode else None)
    run = run_campaign_sync(jobs, mode=a.mode, workdir=workdir, table=table, name=name, spending=spending,
                            summary_path=str(OUT / f"{name}_summary.txt"), echo=True, user_input=sys.stdin.isatty(),
                            variant_planner=P.variant_planner(criteria, profile=a.profile) if llm_mode else None)

    print()
    for did, r in run.results.items():
        job = run.controller.designs[did].job
        print(f"  {did}  {r.status:9s} {run.dispositions[did]:10s} stage {r.stage:9s} reason {r.reason}  | {job.intent}")
        if r.status == "success":
            m = r.metrics
            print(f"      {m.mass_g:.1f} g, {m.max_disp_mm:.4f} mm, SF {m.safety_factor:.2f}")
        elif r.error:
            print(f"      {r.error[:300]}")
    if a.case:
        score_faces(s2.CASES[a.case]["family"], run)
    print(f"\ncampaign {name}: {run.end_reason}")
    print("planning cost:")
    print(ledger.summary(run_id=f"{name}_plan"))
    print("campaign cost:")
    print(ledger.summary(run_id=name))
    print("plan", workdir / "plan.json", "; log", workdir / "events.txt")
    try:
        print("flowchart", run_flowchart.write_flowchart(workdir))
    except Exception as e:                      # a picture must never fail a run
        print("flowchart skipped:", repr(e))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("offline").set_defaults(fn=offline)
    profiles = list(llm.config()["profiles"])
    c = sub.add_parser("criteria")
    c.add_argument("case", nargs="*", choices=list(s2.CASES))
    c.add_argument("--all", action="store_true")
    c.add_argument("--show", action="store_true", help="print generated values next to the hidden spec")
    c.set_defaults(fn=cmd_criteria)
    p = sub.add_parser("plan")
    p.add_argument("case", choices=list(s2.CASES))
    p.add_argument("-n", type=int, default=P.DEFAULT_DESIGNS)
    p.set_defaults(fn=cmd_plan)
    r = sub.add_parser("run")
    r.add_argument("request", nargs="?")
    r.add_argument("--prompt", action="store_true", help="type or paste the request when asked")
    r.add_argument("--case", choices=list(s2.CASES))
    r.add_argument("--active", action="store_true")
    r.add_argument("--yes", action="store_true")
    r.add_argument("-n", type=int, default=P.DEFAULT_DESIGNS)
    r.add_argument("--mode", choices=["static", "rules", "llm", "mixed"], default="llm")
    r.add_argument("--goal", type=int)
    r.add_argument("--spending", help='JSON, for example \'{"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}\'')
    r.add_argument("--table")
    r.add_argument("--workdir")
    r.set_defaults(fn=cmd_run)
    for x in (c, p, r):
        x.add_argument("--profile", choices=profiles)
    args = ap.parse_args()
    sys.exit(args.fn(args))
