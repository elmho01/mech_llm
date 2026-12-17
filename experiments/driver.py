"""One experiment run in its own process, started by run_tests.ipynb.

    python experiments/driver.py plan --dir FOLDER [--active] [--intake-only] [-n 4] [--seed 12345]
        reads FOLDER/request.txt, writes FOLDER/plan.json. The intake and planner calls run inside an AuCaM
        campaign, as they do in run_campaign.py, so AuCaM starts and charges them.

    python experiments/driver.py campaign --plan PLAN.json -- <run_campaign.py options>
        run_campaign.py with its planning step replaced by the saved criteria and jobs, so that two modes start
        from exactly the same designs.

Questions go through FOLDER/prompt.json and FOLDER/inbox.jsonl (the live view's protocol); the notebook answers.
"""
import argparse
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from campaign import calls                     # noqa: E402
from campaign import ledger                    # noqa: E402
from campaign import live_campaign             # noqa: E402
from agents import planner                     # noqa: E402
import run_campaign                            # noqa: E402
from campaign import session                   # noqa: E402
from core.schemas import Brief, BriefFields, JobSpec, Tagged      # noqa: E402

PLAN_SPENDING = {"usd": 0.05, "cpu_hours": 0.2, "gpu_hours": 0.2}


def plan(args):
    folder = pathlib.Path(args.dir).resolve()
    request = (folder / "request.txt").read_text().strip()
    out = {"status": "error", "request": request, "active": args.active, "answers": []}
    keyboard = session.Keyboard(folder, from_view=True)
    campaign = live_campaign.LiveCampaign(name=f"plan_{folder.name}", workdir=folder, mode="rules",
                                          spending=dict(PLAN_SPENDING), summary_path=str(folder / "summary.txt"))

    def drive(c):
        keyboard.feed()
        try:
            with c.model_calls("plan", 1):
                criteria = planner.understand(request)
                out["first_criteria"] = criteria.as_dict()
                if args.active:
                    out["answers"] = planner.ask_assumed(criteria, keyboard.ask)
                    if out["answers"]:
                        criteria = planner.understand(request, out["answers"], criteria)
                        criteria = planner.with_answers(criteria, out["answers"])
                out["brief_request"] = criteria.brief.request          # the request the planner reads
                out["criteria"] = criteria.as_dict()
                if not args.intake_only:
                    jobs = planner.jobs_from(criteria, planner.plan(criteria, args.n), seed=args.seed)
                    out["jobs"] = [j.model_dump(mode="json") for j in jobs]
            out["status"] = "ok"
        except planner.Unsupported as e:
            out.update(status="unsupported", error=e.items)
        except planner.PlannerError as e:          # the model gave no usable brief or plan: a result of the test
            out.update(status="no_answer", error=str(e)[:800])
        except calls.CallRefused as e:             # AuCaM did not make the call: the run did not happen
            out.update(status="error", error=str(e)[:800])
        c.spent()                                  # waits until the last call is in the ledger

    campaign.run(drive)
    spent = ledger.total(campaign.book.rows())
    out["cost"] = {k: spent[k] for k in ("usd", "cloud_tokens", "wall_s", "model_calls")}
    (folder / "plan.json").write_text(json.dumps(out, indent=1))
    return 0


def saved_criteria(saved):
    c = saved["criteria"]
    brief = Brief(**{k: c[k] for k in BriefFields.model_fields},
                  request=saved.get("brief_request", saved["request"]), frame=c["frame"])
    return planner.Criteria(brief, Tagged[list[int]](**c["support_dofs"]), tuple(c.get("not_tested", ())))


def campaign(args):
    saved = json.loads(pathlib.Path(args.plan).read_text())
    criteria, jobs = saved_criteria(saved), [JobSpec.model_validate(j) for j in saved["jobs"]]

    def fixed_plan(request, run_args, rules, keyboard):
        print(planner.describe(criteria))
        return criteria, jobs

    run_campaign.plan_jobs = fixed_plan
    rest = [a for a in args.rest if a != "--"]
    return run_campaign.main([saved["request"], *rest])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--dir", required=True)
    p.add_argument("--active", action="store_true")
    p.add_argument("--intake-only", action="store_true")
    p.add_argument("-n", type=int, default=planner.DEFAULT_DESIGNS)
    p.add_argument("--seed", type=int, default=12345)
    p.set_defaults(fn=plan)
    c = sub.add_parser("campaign")
    c.add_argument("--plan", required=True)
    c.add_argument("rest", nargs=argparse.REMAINDER)
    c.set_defaults(fn=campaign)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
