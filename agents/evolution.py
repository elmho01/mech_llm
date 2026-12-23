"""The evolution agent. It runs between two rounds of a session (session.py): it reads how the designs ended and says
what the next round should do differently.

    advice = review(criteria, outcomes, ...)          # one call, role "evolution"
    criteria = apply_changes(criteria, approved)      # only the changes the user approved

The model writes feedback for the planner, may name one earlier design whose script a new design starts from, and
may propose changes to the locked criteria. It never applies a change: session.py asks the user about each one, and
code drops a proposal that the brief's own checks would not accept. When the call fails, code writes a plain summary
of the failures instead and proposes nothing.
"""
import json
from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict

from core import checks
from controller import controller_llm as C
from controller import controller_prompts as P
from core import defaults as D
from core import llm
from core import prompt_files
from core import scoring as S
from agents.planner import LABELS, Criteria
from core.schemas import Brief, JobSpec, MaterialIn, PlanItem, ResultRecord, Tagged
from stages.sim_job import BUILT_IN, MATERIALS, add_material, check_material, describe_material

LOCKED = ("frame",) + tuple(LABELS)                    # every one of the planner's criteria
# a change of one of these changes what is analysed, so earlier results no longer count; a change of a limit or of
# the priorities only changes how the same results are judged
PHYSICS = ("frame", "envelope", "interfaces", "keep_out", "load", "material", "support_dofs")
TEXT_FIELDS = ("frame", "interfaces", "material")
_CHECKS = checks.load("evolution")
MAX_CHANGES = _CHECKS["max_changes"]
MAX_DEFAULT_CHANGES = _CHECKS["max_default_changes"]
LIMIT_CHARS = {"diagnosis": _CHECKS["diagnosis_max_chars"], "feedback": _CHECKS["feedback_max_chars"],
               "change": _CHECKS["change_max_chars"]}

SYSTEM = prompt_files.fill(prompt_files.get("evolution", "system"), locked_fields=", ".join(LOCKED),
                           materials=", ".join(MATERIALS), diagnosis_max=LIMIT_CHARS["diagnosis"],
                           feedback_max=LIMIT_CHARS["feedback"], change_max=LIMIT_CHARS["change"],
                           max_changes=MAX_CHANGES)


# added to SYSTEM in a mode with open_suggestions
OPEN_RULE = "\n\n" + prompt_files.fill(prompt_files.get("evolution", "open_rule"),
                                          max_default_changes=MAX_DEFAULT_CHANGES)


class ChangeIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: Literal[LOCKED]
    value_json: str
    reason: str


class EvolutionReply(BaseModel):
    """Sent as the response schema."""
    model_config = ConfigDict(extra="forbid")
    diagnosis: str
    feedback: str
    start_from: Optional[str] = None
    change: Optional[str] = None
    locked_changes: list[ChangeIn] = []


class DefaultIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    setting: str
    value_json: str
    reason: str


class OpenEvolutionReply(EvolutionReply):
    default_changes: list[DefaultIn] = []


@dataclass
class Outcome:
    """How one design of one round ended."""
    design_id: str
    round: int
    job: JobSpec
    result: ResultRecord
    script_path: str | None          # the script behind its best solve, else its last valid script
    physics: str                     # physics_key() of the criteria it was made and simulated under
    discarded: bool = False


@dataclass
class Change:
    field: str
    old: object
    new: object
    reason: str = ""
    material: dict | None = None        # the properties of a material that was not known before

    def line(self):
        name = "coordinate frame" if self.field == "frame" else LABELS[self.field]
        text = f"{name}: {_show(self.old)} -> {_show(self.new)}"
        if self.material:
            m = self.material
            text += (f" [new material: E {m['E_mpa'] / 1000:g} GPa, Poisson {m['nu']:g}, density "
                     f"{m['density_t_mm3'] * 1e12:g} kg/m3, yield {m['yield_mpa']:g} MPa]")
        return text


@dataclass
class Advice:
    diagnosis: str = ""
    feedback: str = ""
    start_from: str | None = None
    change: str | None = None
    changes: list = field(default_factory=list)      # Change, not yet approved
    default_changes: list = field(default_factory=list)   # defaults.DefaultChange, not yet approved
    dropped: list = field(default_factory=list)      # proposals code did not accept, as text
    error: str | None = None                         # why the model was not used


def _show(v):
    return v if isinstance(v, str) else json.dumps(v)


# ---------------- the criteria ----------------
def value_of(criteria, name):
    return criteria.brief.frame if name == "frame" else criteria.value(name)


def physics_key(criteria):
    return json.dumps({k: value_of(criteria, k) for k in PHYSICS}, sort_keys=True)


def apply_changes(criteria, changes):
    """New Criteria with the changes. Raises ValueError when the result would not be a valid brief."""
    values = criteria.brief.model_dump()
    dofs = criteria.support_dofs
    for c in changes:
        if c.field == "frame":
            if not isinstance(c.new, str) or not c.new.strip():
                raise ValueError("frame must be a non-empty text")
            values["frame"] = c.new.strip()
        elif c.field == "support_dofs":
            v = c.new
            if not isinstance(v, list) or not v or any(x not in (1, 2, 3) for x in v) or len(set(v)) != len(v):
                raise ValueError("fixed directions must be a non-empty subset of 1, 2, 3")
            dofs = Tagged[list[int]](value=sorted(v), source="stated")
        else:
            if c.material:
                add_material(c.new, c.material)
            values[c.field] = {"value": c.new, "source": "stated"}
    return Criteria(Brief.model_validate(values), dofs, criteria.not_tested)


def _new_material(raw):
    """(name, properties or None) for a material proposed as an object. None: the name is already known and means
    that material. Raises ValueError."""
    item = MaterialIn.model_validate(raw)
    short = item.name.strip().lower().replace(" ", "_").replace("-", "_")
    if short in BUILT_IN:
        return short, None
    name, props = check_material(short, item.properties())
    if name not in MATERIALS:
        return name, props
    if any(abs(MATERIALS[name][k] - v) > 1e-6 * abs(v) for k, v in props.items()):
        raise ValueError(f"{name} already exists with other values ({describe_material(name)}): use another name")
    return name, None


def _checked_change(criteria, item, open_materials=False):
    """(Change, None), or (None, why) for a proposal code does not accept."""
    name = str(item.get("field"))
    if name not in LOCKED:
        return None, f"unknown criterion {name!r}"
    text = str(item.get("value_json", ""))
    try:
        new = json.loads(text)
    except ValueError:
        if name not in TEXT_FIELDS:
            return None, f"{name}: the new value is not JSON"
        new = text                                   # a text given without its quotes
    old = value_of(criteria, name)
    props = None
    try:
        if name == "material" and open_materials and isinstance(new, dict):
            new, props = _new_material(new)
        try:
            new = value_of(apply_changes(criteria, [Change(name, old, new, material=props)]), name)
        finally:
            if props:                                # not approved yet: forget it again
                MATERIALS.pop(new, None)
    except (ValueError, TypeError) as e:
        return None, f"{name}: {' '.join(str(e).split())[:200]}"
    if new == old:
        return None, f"{name}: the same as now"
    return Change(name, old, new, str(item.get("reason") or "")[:300], props), None


# ---------------- the results ----------------
def limit_report(outcome, criteria):
    """The design's metrics against the limits of `criteria`, or None when it has no result."""
    if outcome.result.status != "success":
        return None
    limits = S.default_limits(max_displacement=value_of(criteria, "max_disp_mm"),
                              max_mass=value_of(criteria, "max_mass_g"),
                              min_safety_factor=value_of(criteria, "min_safety_factor"))
    return C.limit_report(outcome.result.metrics.model_dump(), limits, None)


def meets(outcome, criteria):
    """Does this design count toward the goal under the criteria as they are now?"""
    if outcome.discarded or outcome.physics != physics_key(criteria):
        return False
    report = limit_report(outcome, criteria)
    return report is not None and all(c["ok"] for c in report["limits"]) and not unconfirmed(outcome, report)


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
        row["meets_every_limit"] = all(c["ok"] for c in report["limits"])
        if unconfirmed(outcome, report):
            row["unconfirmed"] = "close to a limit and not solved finer: it does not count toward the goal"
        if outcome.physics != physics_key(criteria):
            row["note"] = "simulated under criteria that have since changed"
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
            return (2, 0.0)
        miss = sum(c["violation"] for c in report["limits"] if c["violation"] is not None)
        return (0 if o.physics == physics_key(criteria) else 1, miss)

    return min(able, key=distance)


def seed_job(start, criteria, round_no, seed):
    """A job that carries the earlier design's instructions, under the criteria as they are now."""
    old = start.job
    prompt = old.prompt
    material = value_of(criteria, "material")
    if old.requirements.material != material:       # the old instructions may name the old material
        prompt += f"\nThe material is now {material}. This replaces any material named above."
    item = PlanItem(intent=old.intent, prompt=prompt, setup_prompt=old.setup_prompt,
                    param_ranges=old.param_ranges, parent_ids=[start.design_id])
    return JobSpec.from_plan(criteria.brief, item, round=round_no, seed=seed,
                             support_dofs=list(criteria.support_dofs.value))


def seed_hint(start, criteria, change):
    """The first CAD launch's hint: the earlier script, what it scored if that still holds, and what to change."""
    script = script_text(start)
    report = limit_report(start, criteria)
    if report is not None and start.physics == physics_key(criteria):
        mesh = start.result.mesh or {}
        sized = f"{mesh['n_nodes']:,}-node" if "elements_across" in mesh else "coarse"   # setup_prepares: no levels
        report["fidelity"] = report.get("fidelity") or sized
        if all(c["ok"] for c in report["limits"]):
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


def review(criteria, outcomes, *, round_no, rounds, end_reason, notes=(), earlier=(), tips=(), decided=(),
           values=None, draft=None, profile=None, seed=None, timeout_s=120):
    """Advice for round round_no + 1. notes: what the controller wrote during the round. earlier: the feedback of
    earlier reviews. tips: what the user typed. decided: the changes the user already approved or rejected. values:
    defaults.current() in a mode with open_suggestions, else None: new materials and default changes can be proposed
    only with it. draft: the Advice the user has just read and answered (the last of the tips), to be revised.
    Never raises for a model failure."""
    user = ["The user's request:", criteria.brief.request, "", "Criteria:", json.dumps(criteria.as_dict()), "",
            f"Round {round_no} of at most {rounds} ended: {end_reason}.", "",
            "Designs of all rounds:", json.dumps([summary_row(o, criteria) for o in outcomes])]
    for title, items in (("Notes from the campaign controller:", notes),
                         ("Feedback given before earlier rounds:", earlier),
                         ("Tips and messages from the user (follow them):", tips),
                         ("Changes the user has already decided (do not propose a rejected one again unless a newer "
                          "message asks for it):", decided)):
        if items:
            user += ["", title] + [f"- {x}" for x in items]
    if draft is not None:
        plan = {"diagnosis": draft.diagnosis, "feedback": draft.feedback, "start_from": draft.start_from,
                "change": draft.change,
                "proposed_changes": [{"change": c.line(), "reason": c.reason}
                                     for c in draft.changes + draft.default_changes]}
        user += ["", prompt_files.get("evolution", "revise_plan"), json.dumps(plan)]
    system, schema = SYSTEM, EvolutionReply
    if values is not None:
        system, schema = SYSTEM + OPEN_RULE, OpenEvolutionReply
        user += ["", "Materials: " + ", ".join(MATERIALS), "", "Defaults of this run:"]
        user += [f"- {k} = {json.dumps(v)}" for k, v in values.items()]
    try:
        reply = llm.complete("evolution", [{"role": "system", "content": system},
                                           {"role": "user", "content": "\n".join(user)}],
                             profile=profile, seed=seed, temperature=0.3, schema=schema, timeout_s=timeout_s)
        obj = reply.json()
        if not isinstance(obj, dict) or not str(obj.get("feedback") or "").strip():
            raise ValueError("the reply has no feedback")
    except Exception as e:                  # an API error, a refusal, an unreadable reply: the session goes on
        return Advice(feedback=_plain_feedback(criteria, outcomes)[:LIMIT_CHARS["feedback"]],
                      error=f"{type(e).__name__}: {e}"[:300])

    def text(key):
        return str(obj.get(key) or "").strip()[:LIMIT_CHARS[key]]

    advice = Advice(diagnosis=text("diagnosis"), feedback=text("feedback"), change=text("change") or None,
                    start_from=obj.get("start_from") or None)
    proposals = obj.get("locked_changes")
    for item in (proposals if isinstance(proposals, list) else []):
        change, why = (_checked_change(criteria, item, values is not None) if isinstance(item, dict)
                       else (None, "not an object"))
        if change is None:
            advice.dropped.append(why)
        elif any(c.field == change.field for c in advice.changes):
            advice.dropped.append(f"{change.field}: proposed twice")
        elif len(advice.changes) >= MAX_CHANGES:
            advice.dropped.append(f"{change.field}: more than {MAX_CHANGES} changes")
        else:
            advice.changes.append(change)
    if values is not None:
        wanted = []
        for item in (obj.get("default_changes") if isinstance(obj.get("default_changes"), list) else []):
            if not isinstance(item, dict):
                advice.dropped.append("not an object")
                continue
            text_value = str(item.get("value_json", ""))
            try:
                value = json.loads(text_value)
            except ValueError:
                value = text_value                   # a text given without its quotes; checked like any value
            wanted.append({"setting": item.get("setting"), "value": value, "reason": item.get("reason")})
        changes, dropped = D.proposals(wanted, values)
        advice.default_changes = changes[:MAX_DEFAULT_CHANGES]
        advice.dropped += dropped + [f"{c.path}: more than {MAX_DEFAULT_CHANGES} default changes"
                                     for c in changes[MAX_DEFAULT_CHANGES:]]
    return advice
