"""Run one design campaign from a natural-language request.

    python run_campaign.py "A 6061 aluminum bracket that bolts to a wall and carries 20 kg ..."
    python run_campaign.py --prompt          # type or paste the request when asked

What happens:
  1. The planner turns the request into criteria (load, material, limits, ...) and N design ideas.
     The criteria are shown for approval: Enter launches, q aborts, any other text asks for a change.
  2. AuCaM runs the campaign. Each design goes through CAD, face selection and a simulation, and the
     controller decides what follows each stage.
  3. The results, the cost and a flowchart of the run are printed and saved.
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
  --active                         ask about every value the planner assumed
  --goal N                         stop early when N designs meet every limit
  --rounds N                       the most rounds to run (default value_table.json rounds.max_rounds; 1: no rounds)
  --spending JSON                  cap for all rounds together, e.g. '{"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}'
  --profile P                      model placement: hybrid, all_cloud or all_local
  --table PATH                     a value table other than value_table.json
  --workdir DIR                    where the run is written (default runs/campaigns/<timestamp>)

The cloud models need ANTHROPIC_API_KEY. Output goes to runs/campaigns/.
"""
import argparse
import datetime
import json
import pathlib
import select
import sys

import ledger
import llm
import planner
import run_flowchart
import session
from budget import limits_from_option
from exec_campaign import MODES, load_mode, load_table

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
def plan_jobs(request, args, name, rules):
    """(criteria, jobs) from the planner, with the user's approval. None when the user aborts; exits when the
    request cannot be planned."""
    with ledger.tags(run_id=f"{name}_plan"):
        return planner.prepare(request, args.n, active=args.active, approve=not args.yes, profile=args.profile,
                               new_materials=rules.open_suggestions)


def make_table(args):
    table = load_table(args.table)
    if args.profile:
        table["settings"]["profile"] = args.profile
    if args.goal:
        table["goal"]["feasible_designs"] = args.goal
    return table


def save_plan(workdir, request, criteria, jobs):
    workdir.mkdir(parents=True, exist_ok=True)
    plan = {"request": request, "criteria": criteria.as_dict(), "jobs": [j.model_dump(mode="json") for j in jobs]}
    (workdir / "plan.json").write_text(json.dumps(plan, indent=1))


# ---------------- the report ----------------
def print_designs(run):
    print()
    for design_id, result in run.results.items():
        intent = run.controller.designs[design_id].job.intent
        print(f"  {design_id}  {result.status:9s} {run.dispositions[design_id]:10s} "
              f"stage {result.stage:9s} reason {result.reason}  | {intent}")
        if result.status == "success":
            m = result.metrics
            print(f"      {m.mass_g:.1f} g, {m.max_disp_mm:.4f} mm, SF {m.safety_factor:.2f}")
        elif result.error:
            print(f"      {result.error[:300]}")


def print_report(run, name, workdir):
    print_designs(run)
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


# ---------------- the command ----------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run one design campaign from a natural-language request.")
    ap.add_argument("request", nargs="?", help="the design request, in quotes")
    ap.add_argument("--prompt", action="store_true", help="type or paste the request when asked")
    ap.add_argument("--mode", default="llm", help=f"one of {', '.join(MODES)} (the columns of settings/modes.csv)")
    ap.add_argument("-n", type=int, default=planner.DEFAULT_DESIGNS, help="designs to start with")
    ap.add_argument("--yes", action="store_true", help="launch without asking for approval")
    ap.add_argument("--active", action="store_true", help="ask about every value the planner assumed")
    ap.add_argument("--goal", type=int, help="stop early when this many designs meet every limit")
    ap.add_argument("--rounds", type=int, help="the most rounds to run (1: a single campaign)")
    ap.add_argument("--spending", help='JSON cap, for example \'{"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}\'')
    ap.add_argument("--profile", choices=list(llm.config()["profiles"]))
    ap.add_argument("--table", help="a value table JSON file (default: value_table.json)")
    ap.add_argument("--workdir", help="where the run is written")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rules = load_mode(args.mode)                # checked before the planner spends anything
    table = make_table(args)
    if args.rounds is not None and args.rounds < 1:
        raise SystemExit("--rounds must be at least 1")
    rounds = (args.rounds or table["rounds"]["max_rounds"]) if rules.round_end else 1
    request = read_request(args)
    stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
    name = f"campaign_{rules.name}_{stamp}"

    first = f"{name}_r1" if rounds > 1 else name        # the first campaign's run id
    try:
        planned = plan_jobs(request, args, first, rules)
    except planner.Unsupported as e:
        print("\nAborted: the request needs a test this system cannot run:")
        for item in e.items:
            print("  -", item)
        return 2
    except planner.PlannerError as e:
        raise SystemExit(str(e))
    if planned is None:
        print("aborted, nothing launched")
        return 0
    criteria, jobs = planned

    workdir = pathlib.Path(args.workdir) if args.workdir else OUT / stamp
    OUT.mkdir(parents=True, exist_ok=True)

    session.run_session(
        criteria, jobs, rules=rules, table=table, workdir=workdir, name=name,
        spending=limits_from_option(args.spending, rules.cloud_controller or rounds > 1), rounds=rounds,
        profile=args.profile, approve=not args.yes, summary_dir=OUT, save=save_plan, report=print_report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
