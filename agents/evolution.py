"""The evolution agent. Between two rounds (session.py) it reads how the designs ended and says what the next round
should do differently: feedback for the planner, and one earlier design whose script a new design can start from.

    advice = review(criteria, outcomes, ...)          # one call, role "evolution"

The criteria never change during a session. When the call fails, code writes a plain summary of the results instead.
"""
import json
from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, ConfigDict

from controller import controller_llm as C
from controller import controller_prompts as P
from core import checks
from core import files
from core import llm
from core import scoring
from core.schemas import JobSpec, PlanItem, ResultRecord

_CHECKS = checks.load("evolution")
LIMIT_CHARS = {"diagnosis": _CHECKS["diagnosis_max_chars"], "feedback": _CHECKS["feedback_max_chars"],
               "change": _CHECKS["change_max_chars"]}
SYSTEM = files.fill(files.prompt("evolution", "system"), diagnosis_max=LIMIT_CHARS["diagnosis"],
                    feedback_max=LIMIT_CHARS["feedback"], change_max=LIMIT_CHARS["change"])


class EvolutionReply(BaseModel):
    """Sent as the response schema."""
    model_config = ConfigDict(extra="forbid")
    diagnosis: str
    feedback: str
    start_from: Optional[str] = None
    change: Optional[str] = None


@dataclass
class Outcome:
    """How one design of one round ended."""
    design_id: str
    round: int
    job: JobSpec
    result: ResultRecord
    script_path: str | None          # the script behind its best solve, else its last valid script
    discarded: bool = False


@dataclass
class Advice:
    diagnosis: str = ""
    feedback: str = ""
    start_from: str | None = None    # the id of the design whose script a new design starts from
    change: str | None = None        # what to change in that script
    error: str | None = None         # why the model was not used


# ---------------- the results ----------------
def limits_of(criteria):
    return {key: criteria.value(key) for key in scoring.LIMIT_KEYS}


def limit_report(outcome, criteria):
    """The design's metrics against the limits, or None when it has no result."""
    if outcome.result.status != "success":
        return None
    return scoring.check(outcome.result.metrics.model_dump(), limits_of(criteria))


def meets(outcome, criteria):
    """Does this design count toward the goal?"""
    report = None if outcome.discarded else limit_report(outcome, criteria)
    return report is not None and report["feasible"] and not unconfirmed(outcome, report)


def unconfirmed(outcome, report):
    """Close to a limit without the finer solve the mode asks for (refine_near_limit)."""
    margin = outcome.result.confirm_margin
    return margin is not None and bool(C.near_in(report, margin))


def summary_row(outcome, criteria):
    """One design as the evolution agent and the planner read it."""
    r = outcome.result
    row = {"design": outcome.design_id, "round": outcome.round, "intent": outcome.job.intent,
           "from": outcome.job.parent_ids[0] if outcome.job.parent_ids else None}
    report = limit_report(outcome, criteria)
    if report is not None:
        row["results"] = C.limit_lines(report)
        row["meets_every_limit"] = report["feasible"]
        if unconfirmed(outcome, report):
            row["unconfirmed"] = "close to a limit and not solved finer: it does not count toward the goal"
    else:
        row["failed"] = f"{r.stage}: {r.reason}"
        row["error"] = (r.error or "")[-300:]
        if r.metrics.mass_g is not None:
            row["mass_g"] = round(r.metrics.mass_g, 1)
    if r.warnings:
        row["warnings"] = [w[:160] for w in r.warnings[:3]]
    if outcome.discarded:
        row["discarded"] = True
    return {k: v for k, v in row.items() if v is not None}


# ---------------- the design to start from ----------------
def script_text(outcome):
    """The design's CAD script, or None (none saved, unreadable, or the design was discarded)."""
    if not outcome.script_path or outcome.discarded:
        return None
    try:
        with open(outcome.script_path) as f:
            return f.read()
    except OSError:
        return None


def pick_start(wanted, outcomes, criteria):
    """The design a new one starts from: the agent's choice if it has a script, else the closest to the limits
    (simulated designs before ones that only built). None when no design has a script."""
    able = [o for o in outcomes if script_text(o) is not None]
    if not able:
        return None
    for o in reversed(able):
        if o.design_id == wanted:
            return o

    def distance(o):
        report = limit_report(o, criteria)
        if report is None:
            return (1, 0.0)
        return (0, report["total_violation"])

    return min(able, key=distance)


def seed_job(start, criteria, round_no, seed):
    """A job that carries the earlier design's instructions."""
    old = start.job
    item = PlanItem(intent=old.intent, prompt=old.prompt, setup_prompt=old.setup_prompt,
                    param_ranges=old.param_ranges, parent_ids=[start.design_id])
    return JobSpec.from_plan(criteria.brief, item, round=round_no, seed=seed,
                             support_dofs=list(criteria.support_dofs.value))


def seed_hint(start, criteria, change):
    """The first CAD launch's hint: the earlier script, what it scored, and what to change."""
    script = script_text(start)
    report = limit_report(start, criteria)
    if report is not None:
        mesh = start.result.mesh or {}
        sized = f"{mesh['n_nodes']:,}-node" if "elements_across" in mesh else "coarse"   # setup_prepares: no levels
        report["fidelity"] = report.get("fidelity") or sized
        if report["feasible"]:
            base = "\n".join([P.SEED_PASSING_INTRO, "```python", script, "```", *C.limit_lines(report),
                              P.SEED_PASSING_TASK])
            return C.compose_hint(base, change)
        return C.variant_hint("from_parent", script, report, change)
    base = "\n".join([P.SEED_INTRO, "```python", script, "```", P.SEED_TASK])
    return C.compose_hint(base, change)


# ---------------- the call ----------------
def _plain_feedback(criteria, outcomes):
    """What code says when the model cannot: how each design of the last round ended."""
    last = max((o.round for o in outcomes), default=0)
    lines = []
    for o in (o for o in outcomes if o.round == last):
        row = summary_row(o, criteria)
        what = "; ".join(x.lstrip("- ") for x in row["results"]) if "results" in row else f"failed at {row['failed']}"
        lines.append(f"- {o.design_id} ({o.job.intent[:100]}): {what}")
    return "Results of the last round. Avoid what failed and close the gaps:\n" + "\n".join(lines)


def review(criteria, outcomes, *, round_no, rounds, end_reason, notes=(), earlier=(), tips=(), draft=None,
           profile=None, seed=None, timeout_s=120):
    """Advice for round round_no + 1. notes: what the controller wrote during the round. earlier: the feedback of
    earlier reviews. tips: what the user typed. draft: the Advice the user has just read and answered (the last of
    the tips), to be revised. Never raises for a model failure."""
    user = ["The user's request:", criteria.brief.request, "", "Criteria:", json.dumps(criteria.as_dict()), "",
            f"Round {round_no} of at most {rounds} ended: {end_reason}.", "",
            "Designs of all rounds:", json.dumps([summary_row(o, criteria) for o in outcomes])]
    for title, items in (("Notes from the campaign controller:", notes),
                         ("Feedback given before earlier rounds:", earlier),
                         ("Tips and messages from the user (follow them):", tips)):
        if items:
            user += ["", title] + [f"- {x}" for x in items]
    if draft is not None:
        plan = {"diagnosis": draft.diagnosis, "feedback": draft.feedback, "start_from": draft.start_from,
                "change": draft.change}
        user += ["", files.prompt("evolution", "revise_plan"), json.dumps(plan)]
    try:
        reply = llm.complete("evolution", [{"role": "system", "content": SYSTEM},
                                           {"role": "user", "content": "\n".join(user)}],
                             profile=profile, seed=seed, temperature=0.3, schema=EvolutionReply, timeout_s=timeout_s)
        obj = reply.json()
        if not isinstance(obj, dict) or not str(obj.get("feedback") or "").strip():
            raise ValueError("the reply has no feedback")
    except Exception as e:                  # an API error, a refusal, an unreadable reply: the session goes on
        return Advice(feedback=_plain_feedback(criteria, outcomes)[:LIMIT_CHARS["feedback"]],
                      error=f"{type(e).__name__}: {e}"[:300])

    def text(key):
        return str(obj.get(key) or "").strip()[:LIMIT_CHARS[key]]

    return Advice(diagnosis=text("diagnosis"), feedback=text("feedback"), change=text("change") or None,
                  start_from=obj.get("start_from") or None)
