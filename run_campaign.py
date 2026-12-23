"""Run one design campaign from a natural-language request.

    python run_campaign.py "A 6061 aluminum bracket that bolts to a wall and carries 20 kg ..."
    python run_campaign.py --prompt          # type or paste the request when asked

What happens:
  1. The planner turns the request into criteria (load, material, limits, ...) and N design ideas.
     The criteria are shown for approval: Enter launches, q aborts, any other text asks for a change.
  2. AuCaM runs the campaign. Each design goes through CAD, face selection and a simulation, and the
     controller decides what follows each stage.
  3. The results, the cost and a flowchart of the run are printed and saved.
  Every design is checked before it is simulated: the CAD gate, the mass limit, and the envelope and keep-out boxes.
  In rules, mixed and llm mode a cloud model also looks at pictures of it and has it rebuilt when it looks wrong
  (the CAD picture review). What the run will check is printed at the start, and what was found with each result.
  4. In rules, mixed and llm mode this is one round of up to --rounds (session.py): when a round ends without enough
     designs meeting every limit, the evolution agent reviews it, you approve any change to the criteria, and the
     planner writes the next round's designs. You see what the evolution agent will send before it is sent.
  In mixed and llm mode the request, the evolution agent or a message you type may also bring in a material that is
  not listed, or (between rounds) a new value for any default. Each needs your approval.

Options:
  --mode NAME                      who controls the campaign: static, rules, mixed or llm (default llm),
                                   one column each in settings/modes.csv (see settings/modes.md)
  -n N                             designs to start with
  --yes                            launch without asking for approval
  --active                         ask the few questions that matter most, all at once (any mode); the planner
                                   reads the replies
  --answers PATH                   with --active: reuse the answers saved here, or ask and save them
  --goal N                         stop early when N designs meet every limit
  --cad-review N                   rebuilds the CAD picture review may ask for (0: no review; default value_table.json
                                   settings.cad_review_rounds). No effect in static mode. In llm mode the model may
                                   change it per design
  --round-check N                  llm mode: ask the model whether to end the round after every N failed designs
                                   (0: never; default value_table.json rounds.round_check_every)
  --rounds N                       the most rounds to run (default value_table.json rounds.max_rounds; 1: no rounds)
  --spending JSON                  cap for all rounds together, planning included,
                                   e.g. '{"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}'
  --profile P                      model placement: hybrid, all_cloud or all_local
  --table PATH                     a value table other than value_table.json
  --workdir DIR                    where the run is written (default runs/campaigns/<timestamp>)
  --intake-only                    only read the request into criteria, save them to intake.json, and stop
  --plan-only                      plan the designs, save plan.json, and stop
  --from-plan PATH                 start from the criteria and designs of a saved plan.json, with no planner call

Every round is one AuCaM campaign (live_campaign.py): AuCaM starts every stage and model call of the round, and
the ledger (ledger.csv in the run folder, one row per stage) is the only book. The planner and the evolution agent
between rounds are plain calls, booked in the same ledger.

The live view (python -m ui.live_view) can also launch a campaign, answer its questions and send it messages. It
starts this script with --ui.

The cloud models need ANTHROPIC_API_KEY. Output goes to runs/campaigns/.
"""
import argparse
import datetime
import json
import os
import pathlib
import select
import sys

from campaign import calls
from campaign import ledger
from campaign import live_campaign
from core import llm
from agents import planner
from ui import run_flowchart
from core import runlog
from campaign import session
from campaign.budget import limits_from_option
from campaign.exec_campaign import MODES, load_mode, load_table
from core.schemas import Brief, BriefFields, JobSpec, Tagged

OUT = pathlib.Path("runs/campaigns")


# ---------------- the request ----------------
def _more_input_waiting():
    """True when more input is already there: the rest of a paste."""
    try:
        return bool(select.select([sys.stdin], [], [], 0.2)[0])
    except (OSError, ValueError):
        return False


def ask_request(ask=input, more_waiting=_more_input_waiting):
    """The request typed or pasted at the terminal. An empty line sends it (a blank line inside a paste is
    kept), and so does a line that says END."""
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


def read_request(args):
    if args.request and args.prompt:
        raise SystemExit("give a request in quotes or --prompt, not both")
    request = args.request or ask_request()
    if not request:
        raise SystemExit("no request typed, nothing launched")
    return request


# ---------------- setting up the run ----------------
def plan_jobs(request, args, rules, keyboard):
    """(criteria, jobs) from the planner, with the user's approval. None when the user aborts; exits when the
    request cannot be planned. Its model calls are plain calls, counted and booked in the ledger when it runs inside
    campaign.model_calls."""
    return planner.prepare(request, args.n, active=args.active, approve=not args.yes, profile=args.profile,
                           new_materials=rules.open_suggestions, ask=keyboard.ask, answers_file=args.answers,
                           free=rules.free_questions)


def make_table(args):
    table = load_table(args.table)
    if args.profile:
        table["settings"]["profile"] = args.profile
    if args.goal:
        table["goal"]["feasible_designs"] = args.goal
    if args.cad_review is not None:
        low, high = table["bounds"]["cad_review_rounds"]
        if not low <= args.cad_review <= high:
            raise SystemExit(f"--cad-review must be from {low} to {high}")
        table["settings"]["cad_review_rounds"] = args.cad_review
    if args.round_check is not None:
        if args.round_check < 0:
            raise SystemExit("--round-check must be 0 or more")
        table["rounds"]["round_check_every"] = args.round_check
    return table


def asks_round_check(rules):
    """Is the model asked outright whether to end a round (rounds.round_check_every)? Only where nothing but the
    model ends one on failures."""
    return "llm" in rules.round_end and "failures" not in rules.round_end


def describe_checks(rules, table, rounds):
    """What this run checks and how far it may go, printed before anything is spent."""
    n = table["settings"]["cad_review_rounds"]
    if rules.cad_review == "off":
        review = f"off ({rules.name} mode has none)"
    elif rules.cad_review == "llm":
        review = f"starts at {n} rebuild(s) per design (0: no review); the model may change it per design"
    else:
        review = f"on, up to {n} rebuild(s) per design" if n else "off (cad_review_rounds is 0)"
    lines = ["Every design is checked before it is simulated: CAD gate, mass limit, envelope and keep-out.",
             f"CAD picture review: {review}.",
             f"Goal: {table['goal']['feasible_designs']} designs that meet every limit; rounds: at most {rounds}."]
    if asks_round_check(rules) and rounds > 1:
        every = table["rounds"]["round_check_every"]
        lines.append(f"Round check: the model is asked after every {every} failed designs." if every else
                     "Round check: off (--round-check N turns it on).")
    return "\n".join(lines)


def save_plan(workdir, request, criteria, jobs):
    workdir.mkdir(parents=True, exist_ok=True)
    plan = {"request": request, "criteria": criteria.as_dict(), "jobs": [j.model_dump(mode="json") for j in jobs]}
    (workdir / "plan.json").write_text(json.dumps(plan, indent=1))


def load_plan(path):
    """(criteria, jobs) from a plan.json that save_plan wrote."""
    saved = json.loads(pathlib.Path(path).read_text())
    c = saved["criteria"]
    brief = Brief(**{k: c[k] for k in BriefFields.model_fields},
                  request=saved.get("brief_request", saved["request"]),     # driver.py keeps the replies here
                  frame=c["frame"])
    criteria = planner.Criteria(brief, Tagged[list[int]](**c["support_dofs"]), tuple(c.get("not_tested", ())))
    return criteria, [JobSpec.model_validate(j) for j in saved["jobs"]]


def read_intake(request, args, rules, keyboard):
    """What --intake-only saves: the criteria, or why there are none."""
    new = {"new_materials": rules.open_suggestions, "profile": args.profile}
    try:
        criteria = planner.understand(request, **new)
        first = criteria.as_dict()                  # before any question
        answers = planner.ask_assumed(criteria, keyboard.ask, saved=args.answers, profile=args.profile,
                                      free=rules.free_questions) if args.active else []
        if answers:
            criteria = planner.understand(request, answers, criteria, **new)
    except planner.Unsupported as e:
        print("Refused, needs a test this system cannot run:", e.items)
        return {"request": request, "status": "unsupported", "items": e.items}
    except planner.PlannerError as e:
        print(e)
        return {"request": request, "status": "no_brief", "error": str(e)[:800]}
    print(planner.describe(criteria))
    return {"request": request, "status": "ok", "criteria": criteria.as_dict(), "first_criteria": first,
            "answers": answers}


# ---------------- the report ----------------
def check_line(records):
    """What the CAD checks found on a design's last CAD launch, or None when it made no solid to check."""
    rec = next((r for r in reversed(records) if r.stage == "design" and r.status != "cancelled"), None)
    if rec is None or not rec.step_path:
        return None
    fits = ("fits" if rec.status == "success" else
            "does not fit" if rec.reason == "out_of_bounds" else "not measured")
    review = (rec.geometry or {}).get("cad_review")
    if review is None:
        seen = "not run"
    else:
        seen = (f"{review.get('verdict') or 'no verdict'}, {review.get('rebuilds')} rebuild(s), "
                f"kept {review.get('kept')}")
        if review.get("notes"):
            seen += f" ({'; '.join(review['notes'])[:160]})"
    return f"envelope and keep-out: {fits}; CAD picture review: {seen}"


def print_designs(run):
    print()
    for design_id, result in run.results.items():
        intent = run.controller.designs[design_id].job.intent
        print(f"  {design_id}  {result.status:9s} {run.dispositions[design_id]:10s} "
              f"stage {result.stage:9s} reason {result.reason}  | {intent}")
        checks = check_line(run.controller.designs[design_id].records)
        if checks:
            print(f"      {checks}")
        if result.status == "success":
            m = result.metrics
            print(f"      {m.mass_g:.1f} g, {m.max_disp_mm:.4f} mm, SF {m.safety_factor:.2f}")
        elif result.error:
            print(f"      {result.error[:300]}")


def print_report(run, name, workdir, book):
    print_designs(run)
    print(f"\nround {name}: {run.end_reason}")
    round_no = run.controller.round_no
    print("this round in AuCaM's ledger (planning and review included):")
    print(ledger.table(book.rows(round=round_no)))
    print("plan", workdir / "plan.json", "; log", workdir / "events.txt")
    try:
        print("flowchart", run_flowchart.write_flowchart(workdir))
    except Exception as e:                      # a picture must never fail a run
        print("flowchart skipped:", repr(e))


# ---------------- what the live view reads ----------------
class _Tee:
    """The terminal's output, also kept in <run folder>/console.txt for the live view."""

    def __init__(self, stream, copy):
        self.stream, self.copy = stream, copy

    def write(self, text):
        self.stream.write(text)
        self.copy.write(text)
        self.copy.flush()
        return len(text)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def announce(workdir):
    """OUT/live.json: the run the live view shows unless it is given another."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "live.json").write_text(json.dumps({"pid": os.getpid(), "workdir": str(workdir.resolve())}))


# ---------------- the command ----------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run one design campaign from a natural-language request.")
    ap.add_argument("request", nargs="?", help="the design request, in quotes")
    ap.add_argument("--prompt", action="store_true", help="type or paste the request when asked")
    ap.add_argument("--mode", default="llm", help=f"one of {', '.join(MODES)} (the columns of settings/modes.csv)")
    ap.add_argument("-n", type=int, default=planner.DEFAULT_DESIGNS, help="designs to start with")
    ap.add_argument("--yes", action="store_true", help="launch without asking for approval")
    ap.add_argument("--active", action="store_true", help="ask the questions that matter most before planning")
    ap.add_argument("--answers", metavar="PATH", help="with --active: reuse the answers saved here, or ask and save")
    ap.add_argument("--goal", type=int, help="stop early when this many designs meet every limit")
    ap.add_argument("--cad-review", type=int, metavar="N",
                    help="rebuilds the CAD picture review may ask for (0: no review); no effect in static mode")
    ap.add_argument("--round-check", type=int, metavar="N",
                    help="llm mode: ask whether to end the round after every N failed designs (0: never)")
    ap.add_argument("--rounds", type=int, help="the most rounds to run (1: a single campaign)")
    ap.add_argument("--spending", help='JSON cap, for example \'{"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}\'')
    ap.add_argument("--profile", choices=list(llm.config()["profiles"]))
    ap.add_argument("--table", help="a value table JSON file (default: value_table.json)")
    ap.add_argument("--workdir", help="where the run is written")
    ap.add_argument("--ui", action="store_true",
                    help="started by the live view: questions are answered there, not in a terminal")
    ap.add_argument("--intake-only", action="store_true", help="save the criteria to intake.json and stop")
    ap.add_argument("--plan-only", action="store_true", help="save plan.json and stop")
    ap.add_argument("--from-plan", metavar="PATH", help="start from a saved plan.json instead of the planner")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rules = load_mode(args.mode)                # checked before the planner spends anything
    table = make_table(args)
    if args.rounds is not None and args.rounds < 1:
        raise SystemExit("--rounds must be at least 1")
    rounds = (args.rounds or table["rounds"]["max_rounds"]) if rules.round_end else 1
    if args.cad_review is not None and rules.cad_review == "off":
        print(f"--cad-review is ignored: {rules.name} mode has no CAD picture review")
    if args.round_check is not None and not asks_round_check(rules):
        print(f"--round-check is ignored: {rules.name} mode does not use it")
    saved = load_plan(args.from_plan) if args.from_plan else None
    if saved and args.active:
        print("--active is ignored with --from-plan: the plan is already made")
    request = saved[0].brief.request if saved else read_request(args)
    stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
    name = f"campaign_{rules.name}_{stamp}"
    workdir = pathlib.Path(args.workdir) if args.workdir else OUT / stamp
    workdir.mkdir(parents=True, exist_ok=True)
    spending = limits_from_option(args.spending, rules.cloud_controller or rounds > 1)

    keyboard = session.Keyboard(workdir, from_view=args.ui)
    console = None
    if not args.ui:                  # with --ui the live view already sends the output to console.txt
        (workdir / "inbox.jsonl").unlink(missing_ok=True)
        console = open(workdir / "console.txt", "a")
        sys.stdout = _Tee(sys.stdout, console)
    announce(workdir)
    if not (args.intake_only or args.plan_only):
        print(describe_checks(rules, table, rounds))
    campaign = live_campaign.LiveCampaign(
        name=name, workdir=workdir, table=table, mode=rules, spending=spending,
        summary_path=str(OUT / f"{name}_summary.txt"))
    interactive = args.ui or sys.stdin.isatty()
    runlog.write("request", request=request, options=vars(args), interactive=interactive)
    try:
        return campaign.run(lambda c: drive(c, request, args, rules, table, workdir, name, spending, rounds,
                                            keyboard, interactive, saved))
    finally:
        (workdir / "prompt.json").unlink(missing_ok=True)
        if console is not None:
            sys.stdout = sys.stdout.stream
            console.close()


def drive(campaign, request, args, rules, table, workdir, name, spending, rounds, keyboard, interactive, saved=None):
    """What happens inside the AuCaM campaign: plan, then the rounds. Returns the exit code."""
    keyboard.feed()
    planned = saved
    try:
        if args.intake_only:
            with campaign.model_calls("plan", 1):
                intake = read_intake(request, args, rules, keyboard)
            campaign.spent()                        # waits until the last call is in the ledger
            (workdir / "intake.json").write_text(json.dumps(intake, indent=1))
            return 0
        if planned is None:
            with campaign.model_calls("plan", 1):
                planned = plan_jobs(request, args, rules, keyboard)
    except planner.Unsupported as e:
        print("\nAborted: the request needs a test this system cannot run:")
        for item in e.items:
            print("  -", item)
        return 2
    except planner.PlannerError as e:
        print(e)
        return 1
    except calls.CallRefused as e:
        print("AuCaM did not make the planner's model call:", e)
        return 1
    if planned is None or keyboard.stopped:
        print("aborted, nothing launched")
        return 0
    criteria, jobs = planned
    if args.plan_only:
        campaign.spent()
        save_plan(workdir, criteria.brief.request, criteria, jobs)     # with any --active replies
        return 0

    session.run_session(
        criteria, jobs, campaign=campaign, rules=rules, table=table, workdir=workdir, name=name, spending=spending,
        rounds=rounds, profile=args.profile, approve=not args.yes, save=save_plan, keyboard=keyboard,
        interactive=interactive,
        report=lambda run, run_id, folder: print_report(run, run_id, folder, campaign.book))
    return 0


if __name__ == "__main__":
    sys.exit(main())
