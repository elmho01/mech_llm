"""The evolution agent. Between two rounds (session.py) it reads how the designs ended and says what the next round
should do differently: feedback for the planner, and the earlier designs whose scripts new designs can start from (up to half
of the next round). It reads the CAD scripts of the best designs, so its advice can name dimensions.

    advice = review(criteria, outcomes, ...)          # one call, role "evolution"

The criteria never change during a session. When the call fails, code writes a plain summary of the results instead.
"""
import json
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict

from controller import controller_llm as C
from controller import controller_prompts as P
from core import loading
from core import llm
from core import scoring
from core.schemas import JobSpec, PlanItem, ResultRecord, changed_intent

LIMIT_CHARS = {"diagnosis": 600, "feedback": 2500, "change": 400}      # characters; also written into the prompt
SCRIPTS_SHOWN = 3               # CAD scripts of the best designs that the agent reads
SCRIPT_CHARS = 4000             # of each; a longer script is cut
SYSTEM = loading.fill(loading.prompt("evolution", "system"), diagnosis_max=LIMIT_CHARS["diagnosis"],
                      feedback_max=LIMIT_CHARS["feedback"], change_max=LIMIT_CHARS["change"])


class Start(BaseModel):
    """One new design that starts from an earlier script."""
    model_config = ConfigDict(extra="forbid")
    design: str
    change: str


class EvolutionReply(BaseModel):
    """Sent as the response schema."""
    model_config = ConfigDict(extra="forbid")
    diagnosis: str
    feedback: str
    starts: list[Start]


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
    starts: list = field(default_factory=list)       # (design id, change or None): the scripts new designs start from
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


def score_of(outcome, criteria):
    """The score by the request's priorities, or None when the design does not meet every limit."""
    if not meets(outcome, criteria):
        return None
    row = {"design_id": outcome.design_id, "status": "success", "metrics": outcome.result.metrics.model_dump()}
    ranked = scoring.rank([row], limits_of(criteria), criteria.value("priorities"))
    return ranked[0]["score"] if ranked else None


def best_designs(outcomes, criteria):
    """The designs with a script, best first: those that meet every limit by score, then the other simulated ones by
    how far they miss, then the ones that only built. A script seen twice is listed once."""
    def order(o):
        score = score_of(o, criteria)
        if score is not None:
            return (0, -score)
        report = limit_report(o, criteria)
        if report is None:
            return (2, 0.0)
        return (1, report["total_violation"])

    out, seen = [], set()
    for o in sorted(outcomes, key=order):
        script = script_text(o)
        if script is not None and script not in seen:
            seen.add(script)
            out.append(o)
    return out


def pick_starts(wanted, outcomes, criteria, count):
    """[(Outcome, change or None)], at most `count`: the agent's choices that have a script, in its order, filled up
    with the best designs it did not name. A design may be chosen twice with different changes."""
    able = {o.design_id: o for o in outcomes if script_text(o) is not None}
    picked, seen = [], set()
    for design_id, change in wanted:
        if design_id in able and (design_id, change) not in seen:
            seen.add((design_id, change))
            picked.append((able[design_id], change))
    used = {script_text(o) for o, _ in picked}
    for o in best_designs(outcomes, criteria):
        if script_text(o) not in used:
            picked.append((o, None))
    return picked[:count]


def seed_job(start, criteria, round_no, seed, change):
    """A job that carries the earlier design's instructions, with the change to it in its one-line idea."""
    old = start.job
    item = PlanItem(intent=changed_intent(old.intent, change), prompt=old.prompt, setup_prompt=old.setup_prompt,
                    param_ranges=old.param_ranges, parent_ids=[start.design_id])
    return JobSpec.from_plan(criteria.brief, item, round=round_no, seed=seed,
                             support_dofs=list(criteria.support_dofs.value))


def seed_hint(start, criteria, change):
    """The first CAD launch's hint: the earlier script, what it scored, and what to change."""
    script = script_text(start)
    report = limit_report(start, criteria)
    if report is not None:
        mesh = start.result.mesh or {}
        report["fidelity"] = mesh.get("fidelity") or f"{mesh.get('n_nodes', 0):,}-node"     # llm mode: no levels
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


def scripts_text(outcomes, criteria):
    """The CAD scripts of the best designs, as the agent reads them."""
    out = []
    for o in best_designs(outcomes, criteria)[:SCRIPTS_SHOWN]:
        script = script_text(o)
        if len(script) > SCRIPT_CHARS:
            script = script[:SCRIPT_CHARS] + "\n# ... cut"
        out += [f"Design {o.design_id} (round {o.round}):", "```python", script, "```"]
    return out


def review(criteria, outcomes, *, round_no, rounds, end_reason, n_starts=1, notes=(), earlier=(), tips=(),
           draft=None, seed=None, timeout_s=120):
    """Advice for round round_no + 1. n_starts: how many of its designs may start from an earlier script. notes: what the controller wrote during the round. earlier: the feedback of
    earlier reviews. tips: what the user typed. draft: the Advice the user has just read and answered (the last of
    the tips), to be revised. Never raises for a model failure."""
    user = ["The user's request:", criteria.brief.request, "", "Criteria:", json.dumps(criteria.as_dict()), "",
            f"Round {round_no} of at most {rounds} ended: {end_reason}.", "",
            "Designs of all rounds:"]
    rows = []
    for o in outcomes:
        row, score = summary_row(o, criteria), score_of(o, criteria)
        if score is not None:
            row["score"] = round(score, 3)
        rows.append(row)
    user.append(json.dumps(rows))
    scripts = scripts_text(outcomes, criteria)
    if scripts:
        user += ["", "CAD scripts of the best designs, best first:"] + scripts
    user += ["", f"Entries wanted in starts: {n_starts}."]
    for title, items in (("Notes from the campaign controller:", notes),
                         ("Feedback given before earlier rounds:", earlier),
                         ("Tips from the user (follow them):", tips)):
        if items:
            user += ["", title] + [f"- {x}" for x in items]
    if draft is not None:
        plan = {"diagnosis": draft.diagnosis, "feedback": draft.feedback,
                "starts": [{"design": d, "change": c or ""} for d, c in draft.starts]}
        user += ["", loading.prompt("evolution", "revise_plan"), json.dumps(plan)]
    try:
        reply = llm.complete("evolution", [{"role": "system", "content": SYSTEM},
                                           {"role": "user", "content": "\n".join(user)}],
                             seed=seed, temperature=0.3, schema=EvolutionReply, timeout_s=timeout_s)
        obj = reply.json()
        if not isinstance(obj, dict) or not str(obj.get("feedback") or "").strip():
            raise ValueError("the reply has no feedback")
    except Exception as e:                  # an API error, a refusal, an unreadable reply: the session goes on
        return Advice(feedback=_plain_feedback(criteria, outcomes)[:LIMIT_CHARS["feedback"]],
                      error=f"{type(e).__name__}: {e}"[:300])

    def text(key):
        return str(obj.get(key) or "").strip()[:LIMIT_CHARS[key]]

    starts = []
    for item in obj.get("starts") or []:
        if isinstance(item, dict) and item.get("design"):
            change = str(item.get("change") or "").strip()[:LIMIT_CHARS["change"]]
            starts.append((str(item["design"]).strip(), change or None))
    return Advice(diagnosis=text("diagnosis"), feedback=text("feedback"), starts=starts)
