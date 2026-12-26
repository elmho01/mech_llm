"""A session: one request run as rounds, each its own AuCaM campaign (aucam_run.py).

    campaign = aucam_run.AucamSession(name=..., workdir=..., mode=LLMMode)
    run_session(criteria, jobs, campaign=campaign, workdir=..., name=..., spending=spending)

run_session() at the bottom is the whole story. One round, then:

  1. the evolution agent (evolution.py) reads every design's outcome and writes feedback for the planner
  2. you read it and may answer: feedback has it redone, Enter accepts it, d drops its written feedback, q stops
  3. the planner writes the next round's designs, and you approve them. Up to half of them (at least one) start from
     the CAD scripts of earlier designs
  (with --yes nothing is asked)

The session ends when `goal` designs of all rounds meet every limit, the budget is used up, `rounds` rounds have run, or
you stop it. A design that fails too often is stopped on its own (failure_limit); that never ends a round.

The spending limits are for the whole session. A round gets what is left (books.round_share): divided by the rounds left
when the mode says splits_budget, otherwise all of it. While rounds remain, cloud_reserve_usd is held back for the calls
between rounds.
"""
import json
import pathlib
import sys
from dataclasses import dataclass, field

from agents import evolution, planner
from campaign import books
from campaign.keyboard import STOP_WORDS, Keyboard
from controller.base import RoundInfo
from core import runlog, scoring

# round end reasons after which another round may follow; "compute_exhausted" too, when the round had only a share
NEXT_ROUND_AFTER = ("llm_end_round", "no_further_work", "all_finished")


@dataclass
class Session:
    # what was asked for
    criteria: object                     # planner.Criteria, the same in every round
    campaign: object                     # aucam_run.AucamSession
    workdir: pathlib.Path
    name: str
    goal: int                            # designs that must meet every limit, over all rounds
    spending: dict | None                # the limits of the whole session
    max_rounds: int
    keyboard: Keyboard
    approve: bool = True                 # show each round's designs and wait
    interactive: bool = True             # someone can type
    # what happened
    rounds: list = field(default_factory=list)       # one dict per round, as written to session.json
    outcomes: list = field(default_factory=list)     # evolution.Outcome, every design of every round
    tips: list = field(default_factory=list)         # what you typed about the evolution agent's plans
    earlier: list = field(default_factory=list)      # the evolution agent's feedback of the earlier rounds
    end_reason: str = ""                             # set by the step that ends the session

    def meeting(self):
        """The designs that meet every limit. A script seen twice counts once."""
        out, seen = [], set()
        for o in self.outcomes:
            if not evolution.meets(o, self.criteria):
                continue
            script = evolution.script_text(o)
            if script is not None:
                if script in seen:
                    continue
                seen.add(script)
            out.append(o)
        return out

    def best_first(self):
        """meeting(), best first by the request's priorities (scoring.rank)."""
        meeting = self.meeting()
        rows = [{"design_id": str(i), "status": "success", "metrics": o.result.metrics.model_dump()}
                for i, o in enumerate(meeting)]
        ranked = scoring.rank(rows, evolution.limits_of(self.criteria), self.criteria.value("priorities"))
        return [meeting[int(d["design_id"])] for d in ranked]

    def budget_used_up(self):
        return books.used_up(self.spending, self.campaign.spent())

    def save(self):
        """Write session.json."""
        best = [{"design_id": o.design_id, "round": o.round} for o in self.best_first()]
        (self.workdir / "session.json").write_text(json.dumps(
            {"name": self.name, "request": self.criteria.brief.request, "end_reason": self.end_reason,
             "rounds": self.rounds, "meeting": best}, indent=1, default=str))


# ---------------- a round ----------------
def check_before_round(s):
    if s.keyboard.stop.is_set():
        s.end_reason = "stopped_by_user"
    elif s.budget_used_up():                         # the plan or an earlier round took it
        s.end_reason = "compute_exhausted"


def play_round(s, k, jobs, feedback, hints, save_plan, report):
    """Round k as one AuCaM campaign. Returns its aucam_run.RoundRun."""
    multi, mode = s.max_rounds > 1, s.campaign.mode
    folder = s.workdir / f"round_{k}" if multi else s.workdir
    run_id = f"{s.name}_r{k}" if multi else s.name
    if save_plan:
        save_plan(folder, s.criteria.brief.request, s.criteria, jobs)
    share = books.round_share(s.spending, s.campaign.spent(), s.max_rounds - k + 1, mode.splits_budget,
                              mode.cloud_reserve_usd)
    if multi:
        print(f"\n=== round {k} of at most {s.max_rounds} ===" + (f"  budget {share}" if share else ""))
    run = s.campaign.run_round(
        jobs, workdir=folder, name=run_id, spending=share, echo=True, stop=s.keyboard.stop, first_hints=hints,
        goal=max(1, s.goal - len(s.meeting())),      # designs of earlier rounds count
        earlier_scripts=[evolution.script_text(o) for o in s.meeting()],      # and a copy of one does not
        variant_planner=planner.variant_planner(s.criteria, feedback=feedback),
        round_info=RoundInfo(k, s.max_rounds, feedback or "") if multi else None)
    s.outcomes += collect(run, k)
    s.rounds.append({"round": k, "run_id": run_id, "folder": str(folder), "end_reason": run.end_reason,
                     "criteria": s.criteria.as_dict(),
                     "designs": [evolution.summary_row(o, s.criteria) for o in s.outcomes if o.round == k]})
    s.save()
    if report:
        report(run, run_id, folder)
    return run


def collect(run, round_no):
    """One Outcome per design of a finished round."""
    out = []
    for design_id, result in run.results.items():
        state = run.controller.designs[design_id]
        script = state.best_solve.script_path if state.best_solve is not None else next(
            (r.script_path for r in reversed(state.records) if r.stage == "design" and r.status == "success"), None)
        out.append(evolution.Outcome(design_id=design_id, round=round_no, job=state.job, result=result,
                                     script_path=script, discarded=state.discarded))
    return out


def check_after_round(s, run, k):
    """Set s.end_reason unless another round follows."""
    if s.max_rounds == 1:
        s.end_reason = run.end_reason
        return
    met = len(s.meeting())
    print(f"\nround {k} ended: {run.end_reason}; {met} of {s.goal} designs needed meet every limit")
    # "requirements_met" with too few here: the round counted a design that repeats an earlier round's script
    goes_on = run.end_reason in NEXT_ROUND_AFTER + ("requirements_met",) or (
        run.end_reason == "compute_exhausted" and s.campaign.mode.splits_budget)
    if met >= s.goal:
        s.end_reason = "requirements_met"
    elif not goes_on:
        s.end_reason = run.end_reason
    elif s.budget_used_up():
        s.end_reason = "compute_exhausted"
    elif k >= s.max_rounds:
        s.end_reason = "max_rounds"
    elif s.keyboard.stop.is_set():
        s.end_reason = "stopped_by_user"


# ---------------- between rounds: the evolution agent ----------------
def starts_wanted(n):
    """How many of a round's n designs start from an earlier script."""
    return max(1, n // 2)


def agree_on_advice(s, run, k, n):
    """The evolution agent's advice for round k + 1, redone for as long as you type feedback on it."""
    typed, draft = [], None
    while True:
        with s.campaign.model_calls("evolution", k + 1):
            print("\nasking the evolution agent...")
            advice = evolution.review(
                s.criteria, s.outcomes, round_no=k, rounds=s.max_rounds, end_reason=run.end_reason,
                n_starts=starts_wanted(n), notes=controller_notes(run), earlier=s.earlier, tips=s.tips, draft=draft)
        show_advice(s, advice, k + 1, n)
        runlog.write("evolution_advice", round=k + 1, diagnosis=advice.diagnosis, feedback=advice.feedback,
                     starts=advice.starts, error=advice.error)
        if not (s.approve and s.interactive):
            break
        text = s.keyboard.ask_or("\nYour feedback (the plan is redone with it), or Enter to accept the plan, d to "
                                 "drop its written feedback, q to stop: ", "")
        if text.lower() in STOP_WORDS:
            s.end_reason = "stopped_by_user"
            return advice
        if text.lower() == "d":
            advice.feedback, advice.starts = "", [(d, None) for d, _ in advice.starts]
        if text.lower() in ("", "d"):
            break
        s.tips.append(text)
        typed.append(text)
        draft = None if advice.error else advice     # what you were answering
        if s.budget_used_up():
            print("the budget is used up, so the agent cannot be asked again")
            break
    if advice.feedback:
        s.earlier.append(advice.feedback)
    s.rounds[-1].update(tips=typed, diagnosis=advice.diagnosis, feedback=advice.feedback,
                        starts=advice.starts, agent_error=advice.error)
    s.save()
    if s.budget_used_up():
        s.end_reason = "compute_exhausted"
    return advice


def controller_notes(run, limit=15):
    """What the controller decided and advised during the round, newest last."""
    notes = []
    for row in run.controller.log.decisions:
        for a in row.get("applied") or []:
            text = " ".join(x for x in (a.get("why"), a.get("advice")) if x)
            if text:
                notes.append(f"{a.get('action')} {a.get('design_id') or a.get('parent_id') or ''}: {text}"[:300])
    return notes[-limit:]


def show_advice(s, advice, round_no, n):
    """Everything the evolution agent wants to send on to round round_no."""
    if advice.error:
        print(f"evolution agent unavailable ({advice.error}): a plain summary of the failures would be sent")
    else:
        print(f"\nEvolution agent:\n  diagnosis: {advice.diagnosis}")
    print(f"\nWhat would be sent to the planner of round {round_no}:\n  feedback: {advice.feedback}")
    for start, change in evolution.pick_starts(advice.starts, s.outcomes, s.criteria, starts_wanted(n)):
        print(f"  one design starts from the script of {start.design_id} (round {start.round})"
              + (f", change: {change}" if change else ""))


# ---------------- between rounds: the planner ----------------
def planner_feedback(advice, tips):
    parts = [advice.feedback] if advice.feedback else []
    if tips:
        parts.append("The user's tips (follow them):\n" + "\n".join(f"- {t}" for t in tips))
    return "\n\n".join(parts)


def plan_round(s, advice, feedback, k, n):
    """(jobs, first hints) of round k: n designs, up to half of them from scripts of earlier designs."""
    try:
        with s.campaign.model_calls("plan", k):
            return _plan_until_approved(s, advice, feedback, k, n)
    except Exception as e:                           # keep the results so far
        print("the planner could not write the next round:", f"{type(e).__name__}: {e}"[:300])
        s.end_reason = "planner_failed"
        return [], {}


def _plan_until_approved(s, advice, feedback, k, n):
    starts = evolution.pick_starts(advice.starts, s.outcomes, s.criteria, starts_wanted(n))
    runlog.write("start_designs", round=k, asked_for=advice.starts,
                 chosen=[start.design_id for start, _ in starts])
    seed = 12345 + 1000 * (k - 1)
    history = [evolution.summary_row(o, s.criteria) for o in s.outcomes]
    changes = []                                     # what you asked to change
    while True:
        criteria = planner.with_changes(s.criteria, changes)
        first_jobs, hints = [], {}
        for i, (start, change) in enumerate(starts):    # the designs from earlier scripts take your changes too
            change = "; ".join(x for x in (change, *changes) if x) or None
            job = evolution.seed_job(start, criteria, k, seed + 9 + 10 * i, change)
            first_jobs.append(job)
            hints[job.design_id] = evolution.seed_hint(start, criteria, change)
        n_new = max(0, n - len(first_jobs))
        items = planner.plan(criteria, n_new, changes, feedback=feedback, history=history) if n_new else []
        jobs = first_jobs + planner.jobs_from(criteria, items, seed=seed, round=k)
        if not s.approve:
            return jobs, hints
        print("\n" + planner.describe(criteria))
        print(f"\nDesigns of round {k}:")
        for job in jobs:
            print(f"  - {job.intent}" + (f"  (starts from {job.parent_ids[0]})" if job.parent_ids else ""))
        text = s.keyboard.ask_or(f"\nEnter to launch round {k}, q to stop, or type a change to the designs: ", "q")
        if text.lower() in STOP_WORDS:
            s.end_reason = "stopped_by_user"
        if not text or s.end_reason:
            s.criteria = criteria                    # what you typed stays for the later rounds and variants
            return jobs, hints
        changes.append(text)


# ---------------- the session ----------------
def finish(s):
    """Save and print how the session ended."""
    s.save()
    best = s.best_first()
    runlog.write("session_end", rounds=len(s.rounds), reason=s.end_reason,
                 meet_every_limit=[{"design_id": o.design_id, "round": o.round} for o in best])
    if s.max_rounds > 1:
        print(f"\nsession {s.name} ended after {len(s.rounds)} round(s): {s.end_reason}")
    names = ", ".join(f"{o.design_id} (round {o.round})" for o in best)
    print(f"designs that meet every limit, best first by the request's priorities: {names or 'none'}")
    if s.max_rounds > 1:                             # a single round's report has shown the ledger
        print("\nThe ledger, one row per stage (also in", str(s.campaign.book.path) + ")")
        print(books.table(s.campaign.book.rows()))
        if s.spending:
            spent = s.campaign.spent()
            print("charged against the limits:", {k: spent.get(k, 0) for k in s.spending}, "of", s.spending)
        print("session log", s.workdir / "session.json")


def run_session(criteria, jobs, *, campaign, workdir, name, goal=None, spending=None, rounds=1,
                approve=True, save_plan=None, report=None, keyboard=None):
    """Run the rounds of one request and return the Session. criteria, jobs: the first round's, already approved.
    save_plan(folder, request, criteria, jobs) writes a round's plan.json; report(run, run_id, folder) prints a round's
    results. The others are fields of Session."""
    s = Session(criteria=criteria, campaign=campaign, workdir=workdir, name=name, goal=goal or campaign.mode.goal,
                spending=spending, max_rounds=rounds, keyboard=keyboard or Keyboard(),
                approve=approve, interactive=sys.stdin.isatty())
    s.workdir.mkdir(parents=True, exist_ok=True)
    s.keyboard.start()
    n = len(jobs)
    k, feedback, hints = 1, None, {}
    while True:                          # a step that ends the session sets s.end_reason
        check_before_round(s)
        if s.end_reason:
            break
        run = play_round(s, k, jobs, feedback, hints, save_plan, report)
        check_after_round(s, run, k)
        if s.end_reason:
            break
        advice = agree_on_advice(s, run, k, n)
        if s.end_reason:
            break
        feedback = planner_feedback(advice, s.tips)
        jobs, hints = plan_round(s, advice, feedback, k + 1, n)
        if s.end_reason:
            break
        k += 1
    finish(s)
    return s
