"""O2b: continue a finished one-round run with a second round planned from feedback on its first designs.

    python experiments/round2_from.py --source <one-round run> --workdir <new folder> --keep 3 --spending '<cap JSON>'

Round 1 is the first --keep designs of the source run's plan, with the results they already have: nothing of round 1 is
run again, and the other designs of the source run are not looked at. The evolution agent reviews those designs, the
planner writes --keep new ones, and they run as round 2 in rules mode, with the same steps as a normal session
(campaign/session.py). The cap is for the whole run: what the plan and the kept designs used in the source run is taken
off it first.
"""
import argparse
import json
import pathlib
import sys
from types import SimpleNamespace

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import run_campaign as R                                             # noqa: E402
from agents import evolution                                         # noqa: E402
from campaign import books, session                                  # noqa: E402
from campaign.aucam_run import AucamSession                          # noqa: E402
from campaign.keyboard import Keyboard                               # noqa: E402
from controller.rules_mode import RulesMode                          # noqa: E402
from core.schemas import ResultRecord                                # noqa: E402

GOAL = 50               # no early stop, as in the other experiment runs


def script_of(design_dir, result):
    """The design's CAD script: the one behind its result, else its last valid one, else None."""
    if result.step_path:
        path = pathlib.Path(result.step_path)
        path = (path if path.is_absolute() else REPO / path).with_suffix(".py")
        if path.exists():
            return str(path)
    records = [json.loads(p.read_text()) for p in sorted((design_dir / "stages").glob("*_design.json"))]   # in order
    built = [r for r in records if r.get("status") == "success" and r.get("script_path")]
    return built[-1]["script_path"] if built else None


def first_round(source, jobs):
    """One evolution.Outcome per kept design, read from the source run."""
    saved = json.loads((source / "session.json").read_text())
    discarded = {d["design"] for r in saved["rounds"] for d in r["designs"] if d.get("discarded")}
    out = []
    for job in jobs:
        folder = source / job.design_id
        result = ResultRecord.model_validate_json((folder / "result.json").read_text())
        out.append(evolution.Outcome(design_id=job.design_id, round=1, job=job, result=result,
                                     script_path=script_of(folder, result), discarded=job.design_id in discarded))
    return out


def budget_left(source, jobs, cap):
    """The cap less what the plan and the kept designs used in the source run."""
    kept = {j.design_id for j in jobs}
    spent = books.spending([r for r in books.read(source) if r["stage"] == "plan" or r["design_id"] in kept])
    return {k: max(0.0, v - spent.get(k, 0)) for k, v in cap.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="a finished one-round run")
    ap.add_argument("--workdir", required=True, help="where this run is written")
    ap.add_argument("--keep", type=int, default=3, help="designs of round 1, and of round 2")
    ap.add_argument("--spending", required=True, help="JSON cap of the whole run")
    args = ap.parse_args()

    source, workdir = pathlib.Path(args.source).resolve(), pathlib.Path(args.workdir).resolve()
    criteria, jobs = R.load_plan(source / "plan.json")
    jobs = jobs[:args.keep]
    left = budget_left(source, jobs, json.loads(args.spending))
    if any(v <= 0 for v in left.values()):
        raise SystemExit(f"nothing left of the cap after round 1: {left}")

    workdir.mkdir(parents=True, exist_ok=True)
    R.OUT.mkdir(parents=True, exist_ok=True)            # for the summary
    sys.stdout = R._Tee(sys.stdout, open(workdir / "console.txt", "a"))
    name = f"o2b_feedback_{workdir.name.replace('.', '_')}"
    campaign = AucamSession(name=name, workdir=workdir, mode=RulesMode, round_check_every=RulesMode.round_check_every,
                            summary_path=str(R.OUT / f"{name}_summary.txt"))
    s = session.Session(criteria=criteria, campaign=campaign, workdir=workdir, name=name, goal=GOAL, spending=left,
                        max_rounds=2, keyboard=Keyboard(), approve=False, interactive=False)
    s.outcomes = first_round(source, jobs)
    s.rounds.append({"round": 1, "folder": str(source), "end_reason": "all_finished", "criteria": criteria.as_dict(),
                     "designs": [evolution.summary_row(o, criteria) for o in s.outcomes]})
    s.save()
    s.keyboard.start()

    # the steps of session.run_session from the end of round 1
    finished = SimpleNamespace(end_reason="all_finished",
                               controller=SimpleNamespace(log=SimpleNamespace(decisions=[])))
    advice = session.agree_on_advice(s, finished, 1, args.keep)
    if not s.end_reason:
        feedback = session.planner_feedback(advice, s.tips)
        new_jobs, hints = session.plan_round(s, advice, feedback, 2, args.keep)
    if not s.end_reason:
        run = session.play_round(
            s, 2, new_jobs, feedback, hints, R.save_plan,
            lambda run, run_id, folder: R.print_report(run, run_id, folder, campaign.book))
        session.check_after_round(s, run, 2)
    session.finish(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
