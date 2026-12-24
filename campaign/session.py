"""A session: one request run as rounds, each its own AuCaM campaign (live_campaign.py).

    campaign = live_campaign.LiveCampaign(name=..., workdir=..., table=..., mode=rules, spending=spending)
    campaign.run(lambda c: run_session(criteria, jobs, campaign=c, rules=..., table=..., workdir=..., name=...,
                                       spending=spending))

Each round has its own controller (campaign_controller.py). When a round ends and the session goes on:

  1. the evolution agent (evolution.py) reads every design's outcome and returns feedback for the planner, a design
     to start from
  2. the user reads that plan, then has the one place to type: feedback has the plan redone with it, Enter accepts
     the plan, d drops its written feedback, q stops (not with --yes)
  3. the planner writes the next round's designs, and the user approves them (not with --yes)

Every question can be answered in the terminal or in the live view (Keyboard).

What ends a round is the mode's round_end list (llm, budget_share); a mode with an empty list runs one round.
A design that fails too often is stopped on its own (rounds.design_failure_limit): that never ends a round.
The session ends when goal.feasible_designs designs of all rounds meet every limit, the budget is used
up, value_table.json rounds.max_rounds rounds have run, or the user stops it.

Budget. The spending limits are for the whole session, and the ledger (ledger.py) is what counts: it holds what
AuCaM charged every round and what the plain calls between rounds cost. A round is a campaign whose limits are
what is left, divided by the rounds left with budget_share, otherwise all of it. While rounds remain,
rounds.cloud_reserve_usd is held back for the calls between rounds. Every call counts, the first plan included.
"""
import copy
import json
import pathlib
import queue
import sys
import threading
import time
from dataclasses import dataclass, field

from core import scoring
from agents import evolution
from campaign import ledger
from agents import planner
from core import runlog
from campaign.budget import NEAR_LIMIT
from controller.campaign_controller import STOP_WORDS, RoundInfo

# round end reasons after which another round may follow; "compute_exhausted" too, when the round had only a share
NEXT_ROUND_AFTER = ("llm_end_round", "no_further_work", "all_finished")


class Keyboard:
    """The one reader of what you type. Lines come from the terminal and, with a session folder, from the live view
    (<folder>/inbox.jsonl, one {"text": ...} per line); the question waiting for an answer is in
    <folder>/prompt.json, which the live view shows. The rounds read operator messages from the same queue, and the
    questions between rounds are answered from it, so no old reader can swallow an answer.

    "pause" and "resume" are not queued and answer no question: they set and clear `paused`, which the running round
    and every later one reads. <folder>/paused is there while it is set (the live view reads it)."""

    def __init__(self, folder=None, from_view=False):
        self.folder = pathlib.Path(folder) if folder else None
        self.from_view = from_view           # started by the live view: there is no terminal
        self.lines = queue.Queue()
        self.threads = None
        self.closed = False                  # the terminal's input is closed
        self.stopped = False                 # "stop" or "q" was typed or sent at some point
        self.paused = threading.Event()
        self._mark_paused(False)             # a file left by an earlier run in this folder

    def _mark_paused(self, paused):
        if paused:
            self.paused.set()
        else:
            self.paused.clear()
        if self.folder is None:
            return
        try:
            if paused:
                (self.folder / "paused").write_text("")
            else:
                (self.folder / "paused").unlink(missing_ok=True)
        except OSError:
            pass

    def _put(self, line):
        line = line.strip()
        runlog.write("typed", text=line)
        if line.lower() in ("pause", "resume"):
            paused = line.lower() == "pause"
            self._mark_paused(paused)
            print("paused: no new stage starts until you type resume" if paused else "resumed", flush=True)
            return
        if line.lower() in STOP_WORDS:
            self.stopped = True
            self._mark_paused(False)
        self.lines.put(line)

    def _read_terminal(self):
        try:
            for line in sys.stdin:
                self._put(line)
        except (OSError, ValueError):
            pass
        self.closed = True

    def _read_inbox(self):
        path, done = self.folder / "inbox.jsonl", 0
        while True:
            try:
                data = path.read_bytes()
            except OSError:
                data = b""
            end = data.rfind(b"\n") + 1          # whole lines only
            for raw in data[done:end].splitlines():
                try:
                    text = str(json.loads(raw)["text"])
                except (ValueError, KeyError, TypeError):
                    continue
                print(f"[live view] {text}", flush=True)
                self._put(text)
            done = max(done, end)
            time.sleep(0.5)

    def feed(self):
        """The queue of typed lines; starts reading on the first call."""
        if self.threads is None:
            targets = [] if self.from_view else [self._read_terminal]
            if self.folder is not None:
                targets.append(self._read_inbox)
            self.threads = [threading.Thread(target=t, daemon=True) for t in targets]
            for t in self.threads:
                t.start()
        return self.lines

    def drain(self):
        """Lines typed before the question was asked: taken off the queue, so they cannot answer it."""
        out = []
        while True:
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                if out:
                    runlog.write("typed_before_question", lines=out)
                return out
            if line:
                out.append(line)

    def _show(self, question):
        """Keep the question waiting for an answer where the live view can see it (None: answered)."""
        if self.folder is None:
            return
        path = self.folder / "prompt.json"
        if question is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(json.dumps({"question": question.strip(), "asked": time.time()}))

    def ask(self, prompt):
        """The next line typed or sent. Raises EOFError when nothing can answer. After "stop" every later question is
        answered "q", also when the stop line itself was taken off the queue by drain()."""
        self.feed()
        if self.stopped:
            print(prompt + "q (stopped)", flush=True)
            runlog.write("answer", question=prompt.strip(), answer="q", by="code: stopped earlier")
            return "q"
        print(prompt, end="", flush=True)
        self._show(prompt)
        runlog.write("question", question=prompt.strip())
        try:
            while True:
                try:
                    answer = self.lines.get(timeout=0.5)
                    runlog.write("answer", question=prompt.strip(), answer=answer, by="user")
                    return answer
                except queue.Empty:
                    if self.closed:
                        runlog.write("answer", question=prompt.strip(), answer=None, by="nobody: input closed")
                        raise EOFError
        finally:
            self._show(None)


def _ask(keyboard, prompt, on_eof):
    try:
        return keyboard.ask(prompt)
    except EOFError:
        return on_eof


@dataclass
class Session:
    rounds: list = field(default_factory=list)       # one dict per round, as written to session.json
    outcomes: list = field(default_factory=list)     # evolution.Outcome, every design of every round
    criteria: object = None                          # planner.Criteria, the same in every round
    end_reason: str = ""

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


# ---------------- the budget ----------------
def spent_on(limits, campaign):
    """What the session has been charged (ledger.py), in the dimensions of `limits`."""
    spent = campaign.spent()
    return {k: spent.get(k, 0) for k in limits}


def budget_used_up(limits, spent):
    return any(spent.get(k, 0) >= NEAR_LIMIT * v for k, v in (limits or {}).items() if v)


def round_share(limits, spent, rounds_left, split, reserve_usd):
    """The spending limits of the next round: what is left (divided by rounds_left when `split`), with the reserve
    for the between-round calls taken off the dollars first. None without limits."""
    if not limits:
        return None
    share = {}
    for k, limit in limits.items():
        if not limit:
            share[k] = limit
            continue
        left = max(0.0, limit - spent.get(k, 0))
        if k == "usd" and rounds_left > 1:
            left -= min(reserve_usd, left / 2)
        share[k] = left / rounds_left if split else left
    return share


def next_step(end_reason, rules, round_no, rounds, met, goal, used_up):
    """Why the session ends after this round, or None when another round follows."""
    if met >= goal:
        return "requirements_met"
    # "requirements_met" with too few here: the campaign counted a design that repeats an earlier round's script
    goes_on = end_reason in NEXT_ROUND_AFTER + ("requirements_met",) or (
        end_reason == "compute_exhausted" and "budget_share" in rules.round_end)
    if not goes_on:
        return end_reason
    if used_up:
        return "compute_exhausted"
    return "max_rounds" if round_no >= rounds else None


# ---------------- what a round produced ----------------
def collect(run, round_no):
    """One Outcome per design of a finished campaign."""
    out = []
    for design_id, result in run.results.items():
        state = run.controller.designs[design_id]
        script = state.best_solve.script_path if state.best_solve is not None else next(
            (r.script_path for r in reversed(state.records) if r.stage == "design" and r.status == "success"), None)
        out.append(evolution.Outcome(design_id=design_id, round=round_no, job=state.job, result=result,
                                     script_path=script, discarded=state.discarded))
    return out


def controller_notes(run, limit=15):
    """What the controller decided and advised during the round, newest last."""
    notes = []
    for row in run.decisions:
        for a in row.get("applied") or []:
            text = " ".join(x for x in (a.get("why"), a.get("advice")) if x)
            if text:
                notes.append(f"{a.get('action')} {a.get('design_id') or a.get('parent_id') or ''}: {text}"[:300])
    return notes[-limit:]


# ---------------- between rounds ----------------
def show_proposal(advice, session, round_no):
    """Everything the evolution agent wants to send on to round round_no."""
    if advice.error:
        print(f"evolution agent unavailable ({advice.error}): a plain summary of the failures would be sent")
    else:
        print(f"\nEvolution agent:\n  diagnosis: {advice.diagnosis}")
    print(f"\nWhat would be sent to the planner of round {round_no}:\n  feedback: {advice.feedback}")
    start = evolution.pick_start(advice.start_from, session.outcomes, session.criteria)
    if start is not None:
        print(f"  one design starts from the script of {start.design_id} (round {start.round})")
        if advice.change and advice.start_from == start.design_id:
            print(f"  change to that script: {advice.change}")


def planner_feedback(advice, tips):
    parts = [advice.feedback] if advice.feedback else []
    if tips:
        parts.append("The user's tips (follow them):\n" + "\n".join(f"- {t}" for t in tips))
    return "\n\n".join(parts)


def next_jobs(criteria, session, advice, feedback, *, round_no, n, profile, approve, keyboard):
    """(jobs, first_hints) of round `round_no`, or None when the user stops the session."""
    start = evolution.pick_start(advice.start_from, session.outcomes, criteria)
    runlog.write("start_design", round=round_no, asked_for=advice.start_from,
                 chosen=None if start is None else start.design_id)
    n_new = max(0, n - 1) if start is not None else n
    history = [evolution.summary_row(o, criteria) for o in session.outcomes]
    base_seed = 12345 + 1000 * (round_no - 1)
    notes = []
    while True:
        items = (planner.plan(criteria, n_new, notes, feedback=feedback, history=history, profile=profile)
                 if n_new else [])
        jobs = planner.jobs_from(criteria, items, seed=base_seed, round=round_no)
        hints = {}
        if start is not None:
            job = evolution.seed_job(start, criteria, round_no, base_seed + 9)
            change = advice.change if advice.start_from == start.design_id else None
            hints[job.design_id] = evolution.seed_hint(start, criteria, change)
            jobs = [job] + jobs
        if not approve:
            return jobs, hints
        print("\n" + planner.describe(criteria))
        print(f"\nDesigns of round {round_no}:")
        for job in jobs:
            origin = f"  (starts from {job.parent_ids[0]})" if job.parent_ids else ""
            print(f"  - {job.intent}{origin}")
        keyboard.drain()
        text = _ask(keyboard, f"\nEnter to launch round {round_no}, q to stop, or type a change to the designs: ", "q")
        if not text:
            return jobs, hints
        if text.lower() in STOP_WORDS:
            return None
        notes.append(text)


# ---------------- the session ----------------
def run_session(criteria, jobs, *, campaign, rules, table, workdir, name, spending=None, rounds=1, profile=None,
                approve=True, save=None, report=None, keyboard=None, interactive=None, echo=True):
    """Run the rounds of one request in `campaign` (a live_campaign.LiveCampaign; call this from the function
    its run() calls) and return a Session.

    criteria, jobs: the first round's, already approved. rules: a mode_rules.ModeRules. spending: the campaign's
    limits. rounds: the most rounds to run (1 for a mode without round_end). save(folder, request, criteria, jobs):
    writes a round's plan.json. report(run, run_id, folder): prints a round's results."""
    multi = rounds > 1
    keyboard = keyboard or Keyboard()
    interactive = sys.stdin.isatty() if interactive is None else interactive
    keyboard.feed()                     # from here on every line typed goes through one queue
    n, cfg, goal = len(jobs), table["rounds"], table["goal"]["feasible_designs"]
    request = criteria.brief.request
    session = Session(criteria=criteria)
    tips, earlier = [], []
    feedback, hints = None, {}
    workdir.mkdir(parents=True, exist_ok=True)

    def write():
        (workdir / "session.json").write_text(json.dumps(
            {"name": name, "request": request, "end_reason": session.end_reason,
             "rounds": session.rounds,
             # the designs that meet every limit, best first: what experiments/results.py counts
             "meeting": [{"design_id": o.design_id, "round": o.round} for o in session.best_first()]},
            indent=1, default=str))

    def show_meeting():
        names = ", ".join(f"{o.design_id} (round {o.round})" for o in session.best_first())
        print(f"designs that meet every limit, best first by the request's priorities: {names or 'none'}")

    k = 1
    while True:
        if keyboard.stopped:
            session.end_reason = "stopped_by_user"
            break
        if budget_used_up(spending, spent_on(spending or {}, campaign)):    # the plan or an earlier round took it
            session.end_reason = "compute_exhausted"
            break
        folder = workdir / f"round_{k}" if multi else workdir
        run_id = f"{name}_r{k}" if multi else name
        if save:
            save(folder, request, session.criteria, jobs)
        share = round_share(spending, spent_on(spending or {}, campaign), rounds - k + 1,
                            "budget_share" in rules.round_end, cfg["cloud_reserve_usd"])   # what the plan cost is off
        kept = len(session.meeting())
        this_table = copy.deepcopy(table)
        this_table["goal"]["feasible_designs"] = max(1, goal - kept)     # designs of earlier rounds count
        if multi:
            print(f"\n=== round {k} of at most {rounds} ===" + (f"  budget {share}" if share else ""))
        run = campaign.run_round(
            jobs, workdir=folder, table=this_table, name=run_id, spending=share, echo=echo,
            user_feed=keyboard.feed(),                   # "stop" works in every mode
            paused=keyboard.paused,                      # and so does "pause"
            variant_planner=planner.variant_planner(session.criteria, profile=profile, feedback=feedback)
            if rules.planner_variants else None,
            round_info=RoundInfo(k, rounds, feedback or "") if multi else None,
            first_hints=hints)
        session.outcomes += collect(run, k)
        record = {"round": k, "run_id": run_id, "folder": str(folder), "end_reason": run.end_reason,
                  "criteria": session.criteria.as_dict(),
                  "designs": [evolution.summary_row(o, session.criteria) for o in session.outcomes if o.round == k]}
        session.rounds.append(record)
        if multi:
            write()
        if report:
            report(run, run_id, folder)
        if not multi:
            session.end_reason = run.end_reason
            write()
            runlog.write("session_end", rounds=k, reason=session.end_reason,
                         meet_every_limit=[{"design_id": o.design_id, "round": o.round} for o in session.best_first()])
            show_meeting()
            return session

        met = len(session.meeting())
        why = next_step(run.end_reason, rules, k, rounds, met, goal,
                        budget_used_up(spending, spent_on(spending or {}, campaign)))
        print(f"\nround {k} ended: {run.end_reason}; {met} of {goal} designs needed meet every limit")
        if why:
            session.end_reason = why
            break

        # ---- between rounds ----
        messages = [note["text"] for note in run.controller.user_notes]
        if interactive:
            messages += keyboard.drain()     # typed during the round and not read by the campaign
            if any(x.lower() in STOP_WORDS for x in messages):
                session.end_reason = "stopped_by_user"
                break
        tips += messages
        stopped, draft = False, None
        while True:                                 # again for each piece of feedback on the plan
            with campaign.model_calls("evolution", k + 1):
                print("\nasking the evolution agent...")
                advice = evolution.review(
                    session.criteria, session.outcomes, round_no=k, rounds=rounds, end_reason=run.end_reason,
                    notes=controller_notes(run), earlier=earlier, tips=tips, draft=draft, profile=profile)
            show_proposal(advice, session, k + 1)
            runlog.write("evolution_advice", round=k + 1, diagnosis=advice.diagnosis, feedback=advice.feedback,
                         start_from=advice.start_from, change=advice.change, error=advice.error)
            if not (approve and interactive):
                break
            keyboard.drain()
            text = _ask(keyboard, "\nYour feedback (the plan is redone with it), or Enter to accept the plan, d to "
                                  "drop its written feedback, q to stop: ", "")
            if not text:
                break
            if text.lower() in STOP_WORDS:
                stopped = True
                break
            if text.lower() == "d":
                advice.feedback, advice.change = "", None
                break
            tips.append(text)
            messages.append(text)
            draft = None if advice.error else advice     # what the user was answering
            if budget_used_up(spending, spent_on(spending or {}, campaign)):
                print("the budget is used up, so the agent cannot be asked again")
                break
        if stopped:
            session.end_reason = "stopped_by_user"
            break
        if advice.feedback:
            earlier.append(advice.feedback)
        record.update(tips=messages, diagnosis=advice.diagnosis, feedback=advice.feedback,
                      start_from=advice.start_from, agent_error=advice.error)
        write()
        if budget_used_up(spending, spent_on(spending or {}, campaign)):
            session.end_reason = "compute_exhausted"
            break
        feedback = planner_feedback(advice, tips)
        try:
            with campaign.model_calls("plan", k + 1):
                planned = next_jobs(session.criteria, session, advice, feedback, round_no=k + 1, n=n,
                                    profile=profile, approve=approve, keyboard=keyboard)
        except Exception as e:                       # keep the results so far
            print("the planner could not write the next round:", f"{type(e).__name__}: {e}"[:300])
            session.end_reason = "planner_failed"
            break
        if planned is None:
            session.end_reason = "stopped_by_user"
            break
        jobs, hints = planned
        k += 1

    write()
    print(f"\nsession {name} ended after {k} round(s): {session.end_reason}")
    runlog.write("session_end", rounds=k, reason=session.end_reason,
                 meet_every_limit=[{"design_id": o.design_id, "round": o.round} for o in session.best_first()])
    show_meeting()
    print("\nThe ledger, one row per stage (also in", str(campaign.book.path) + ")")
    print(ledger.table(campaign.book.rows()))
    if spending:
        print("charged against the limits:", spent_on(spending, campaign), "of", spending)
    print("session log", workdir / "session.json")
    return session
