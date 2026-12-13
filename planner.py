"""The planner agent. It turns a request into criteria, then into one job spec per design.

    criteria, jobs = prepare("I need a bracket that ...", n=4)       # None if the user aborts
    run_campaign_sync(jobs, mode="llm", spending=..., variant_planner=variant_planner(criteria))

Two model calls with code between them:

  understand   role "intake": the request becomes the criteria (frame, interfaces, loads, material, limits, fixed
               directions), each value marked stated or assumed. A test the request asks for that the analysis
               cannot run raises Unsupported: nothing is planned or launched. Checks it only implies are listed
               as not tested.
  plan         role "planner": the criteria become N designs, each with instructions for the CAD model (intent,
               prompt) and for the setup model (setup_prompt). Code copies the criteria into every job, so a design
               cannot change them.
  another      role "planner": one more design during a campaign, when the controller wants a fresh variant.
"""
import json
from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, Field

import checks
import llm
import prompt_files
from schemas import Brief, BriefFields, JobSpec, MaterialIn, PlanItem, Requirements, Strict, Tagged
from sim_job import BUILT_IN, MATERIALS, add_material, describe_material, save_material, saved_materials

_CHECKS = checks.load("planner")
ATTEMPTS = _CHECKS["attempts"]                      # one answer, and one correction if code rejects it
DEFAULT_DESIGNS = _CHECKS["designs_per_round"]
LIMITS = {"intent": _CHECKS["intent_max_chars"], "prompt": _CHECKS["prompt_max_chars"],
          "setup_prompt": _CHECKS["setup_prompt_max_chars"]}      # characters
AXES = "xyz"

LABELS = {
    "envelope": "envelope (mm)", "interfaces": "interfaces", "keep_out": "keep-out boxes", "load": "load [fx, fy, fz] (N)",
    "material": "material", "max_disp_mm": "maximum deflection (mm)", "max_mass_g": "maximum mass (g)",
    "min_safety_factor": "minimum safety factor", "priorities": "priorities", "support_dofs": "fixed directions (1=x 2=y 3=z)",
}

CRITERIA_SYSTEM = prompt_files.fill(prompt_files.get("intake", "system"), materials=", ".join(MATERIALS))

# added to CRITERIA_SYSTEM in a mode with open_suggestions
NEW_MATERIAL_RULE = "\n\n" + prompt_files.get("intake", "new_material_rule")

PLAN_SYSTEM = prompt_files.fill(prompt_files.get("planner", "system"), intent_max=LIMITS["intent"],
                                prompt_max=LIMITS["prompt"], setup_prompt_max=LIMITS["setup_prompt"])


class CriteriaReply(BriefFields):
    """What the intake call returns: the tagged brief fields plus what the planner now also decides."""
    frame: str
    support_dofs: Tagged[list[int]]
    unsupported: list[str]
    not_tested: list[str] = []


class OpenCriteriaReply(CriteriaReply):
    new_material: Optional[MaterialIn] = None


class DesignReply(PlanItem):
    setup_prompt: str = Field(...)          # required from the planner (hand-written jobs may leave it empty)


class PlanReply(Strict):
    designs: list[DesignReply]


class Unsupported(Exception):
    """The request needs a test this system cannot run."""

    def __init__(self, items):
        self.items = list(items)
        super().__init__("cannot test: " + "; ".join(self.items))


class PlannerError(RuntimeError):
    """The model gave no answer that passes the code check."""


@dataclass
class Criteria:
    """The locked criteria of one request."""
    brief: Brief
    support_dofs: Tagged[list[int]]
    not_tested: tuple = ()               # checks a real part would need that the request did not ask for

    def tagged(self, field):
        return self.support_dofs if field == "support_dofs" else getattr(self.brief, field)

    def value(self, field):
        return _plain(self.tagged(field).value)

    def assumed(self):
        extra = ["support_dofs"] if self.support_dofs.source == "assumed" else []
        return self.brief.assumed() + extra

    def as_dict(self):
        out = {"frame": self.brief.frame}
        for k in LABELS:
            out[k] = {"value": self.value(k), "source": self.tagged(k).source}
        if self.not_tested:
            out["not_tested"] = list(self.not_tested)
        return out


def _plain(v):
    if isinstance(v, BaseModel):
        return v.model_dump()
    if isinstance(v, list):
        return [_plain(x) for x in v]
    return v


def _key(text):
    return " ".join(text.lower().split())


def _ask_model(role, system, user, schema, check, *, profile=None, seed=None, temperature=0.4, timeout_s=None):
    """One model answer that passes `check`, with one correction round."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    problem = None
    for _ in range(ATTEMPTS):
        reply = llm.complete(role, messages, profile=profile, seed=seed, temperature=temperature, schema=schema,
                             timeout_s=timeout_s)
        try:
            return check(reply.json())
        except ValueError as e:              # bad JSON, a schema error, or one of the checks
            problem = str(e)[:800]
            messages = messages + [
                {"role": "assistant", "content": reply.text or "(empty reply)"},
                {"role": "user", "content": prompt_files.fill(prompt_files.get("planner", "correction"),
                                                              problem=problem)}]
    raise PlannerError(f"no usable answer for role {role!r} after {ATTEMPTS} tries: {problem}")


# ---------------- call 1: criteria ----------------
def understand(request, answers=(), previous=None, *, new_materials=False, profile=None, seed=None):
    """The criteria of a request. answers: the user's replies and change requests. previous: the criteria of the
    last round, whose values are kept unless an answer changes them. Raises Unsupported or PlannerError."""
    if not request.strip():
        raise ValueError("the request is empty")
    user = ["Request:", request.strip()]
    if previous is not None:
        user += ["", "Criteria of the last round. Keep every value that the answers below do not change:",
                 json.dumps(previous.as_dict())]
        material = previous.value("material")
        if new_materials and material in MATERIALS and material not in BUILT_IN:
            user.append(f"Properties of {material}, to keep unless an answer changes them: {describe_material(material)}")
    if answers:
        user += ["", 'The user\'s answers (a value taken from them is "stated"):'] + [f"- {a}" for a in answers]

    def check(obj):
        needs = [str(x).strip() for x in (obj.get("unsupported") or []) if str(x).strip()]
        if needs:                            # checked first: such a request may not fill the other fields sensibly
            raise Unsupported(needs)
        if new_materials:                    # before the brief check, which needs the material to be known
            obj = dict(obj)
            new = obj.pop("new_material", None)
            named = obj.get("material")
            named = named.get("value") if isinstance(named, dict) else None
            fixed = BUILT_IN | set(saved_materials())      # a saved material keeps its saved values
            if new and isinstance(obj.get("material"), dict) and str(named).strip().lower().replace(" ", "_").replace("-", "_") not in fixed:
                item = MaterialIn.model_validate(new)
                name = add_material(item.name, item.properties())
                obj["material"] = {**obj["material"], "value": name}
        reply = CriteriaReply.model_validate(obj)
        dofs = reply.support_dofs.value
        if not dofs or not set(dofs) <= {1, 2, 3} or len(set(dofs)) != len(dofs):
            raise ValueError("support_dofs must be a non-empty subset of 1, 2, 3 without repeats")
        if not reply.frame.strip():
            raise ValueError("frame is empty")
        brief = Brief(**reply.model_dump(include=set(BriefFields.model_fields)), request=request.strip(),
                      frame=reply.frame.strip())
        return Criteria(brief, Tagged[list[int]](value=sorted(dofs), source=reply.support_dofs.source),
                        tuple(x.strip() for x in reply.not_tested if x.strip()))

    system, schema = CRITERIA_SYSTEM, CriteriaReply
    if new_materials:
        system, schema = CRITERIA_SYSTEM + NEW_MATERIAL_RULE, OpenCriteriaReply
    return _ask_model("intake", system, "\n".join(user), schema, check, profile=profile, seed=seed, temperature=0.2)


# ---------------- call 2: designs ----------------
def criteria_text(criteria):
    """The locked criteria as the planner reads them."""
    out = Requirements.from_brief(criteria.brief).model_dump()
    out["fixed_directions"] = [AXES[d - 1] for d in criteria.support_dofs.value]
    if criteria.value("material") in MATERIALS:
        out["material_properties"] = describe_material(criteria.value("material"))
    return json.dumps(out)


def _check_plan(obj, n, used):
    reply = PlanReply.model_validate(obj)
    if len(reply.designs) != n:
        raise ValueError(f"{len(reply.designs)} designs, expected exactly {n}")
    seen = {_key(x) for x in used}
    items = []
    for d in reply.designs:
        text = {}
        for name, limit in LIMITS.items():
            text[name] = getattr(d, name).strip()
            if not text[name]:
                raise ValueError(f"{name} is empty")
            if len(text[name]) > limit:
                raise ValueError(f"{name} is {len(text[name])} characters, at most {limit}")
        if _key(text["intent"]) in seen:
            raise ValueError(f"the intent {text['intent']!r} is already used: every design needs its own idea")
        seen.add(_key(text["intent"]))
        items.append(PlanItem(param_ranges=d.param_ranges, parent_ids=[], **text))
    return items


def plan(criteria, n=DEFAULT_DESIGNS, notes=(), *, feedback=None, history=None, profile=None, seed=None):
    """n PlanItems for the criteria. notes: what the user asked to change when shown an earlier plan.
    feedback, history: for a later round of a session, the evolution agent's feedback and the earlier designs."""
    if n < 1:
        raise ValueError("n must be at least 1")
    user = ["The user's request:", criteria.brief.request, "", "Criteria:", criteria_text(criteria), "",
            prompt_files.fill(prompt_files.get("planner", "all_designs"), n=n)]
    if history:
        user += ["", "Designs of the earlier rounds:", json.dumps(history)]
    if feedback:
        user += ["", prompt_files.get("planner", "follow_feedback"), feedback]
    if notes:
        user += ["", "The user asked for these changes:"] + [f"- {x}" for x in notes]
    return _ask_model("planner", PLAN_SYSTEM, "\n".join(user), PlanReply, lambda obj: _check_plan(obj, n, []),
                      profile=profile, seed=seed)


def another(criteria, history, advice=None, *, feedback=None, profile=None, seed=None, timeout_s=None):
    """One more design. history: one dict per earlier design (design, intent, state, and its results against the
    limits or how it failed). advice: the controller's note on what to try."""
    used = [h.get("intent", "") for h in history]
    user = ["The user's request:", criteria.brief.request, "", "Criteria:", criteria_text(criteria), "",
            "Designs so far:", json.dumps(history), "",
            prompt_files.get("planner", "another_design")]
    if feedback:
        user += ["", "Feedback on the earlier rounds:", feedback]
    if advice:
        user += ["", f"Advice from the campaign controller: {advice}"]
    return _ask_model("planner", PLAN_SYSTEM, "\n".join(user), PlanReply, lambda obj: _check_plan(obj, 1, used)[0],
                      profile=profile, seed=seed, timeout_s=timeout_s)


def variant_planner(criteria, *, profile=None, timeout_s=90, feedback=None):
    """The function run_campaign(variant_planner=...) takes: (history, advice) -> PlanItem."""
    return lambda history, advice: another(criteria, history, advice, feedback=feedback, profile=profile,
                                           timeout_s=timeout_s)


def jobs_from(criteria, items, *, seed=12345, round=1):
    """Job specs: each design's instructions plus the criteria, copied by code."""
    return [JobSpec.from_plan(criteria.brief, item, round=round, support_dofs=list(criteria.support_dofs.value),
                              seed=seed + 10 * i)
            for i, item in enumerate(items)]


# ---------------- the user ----------------
def describe(criteria):
    """The criteria as shown for approval. The designs are left out; they are saved in the run's plan.json."""
    mark = {k: " *" if k in criteria.assumed() else "" for k in LABELS}
    lines = ["Criteria (* = assumed)", f"  coordinate frame: {criteria.brief.frame}"]
    for k, label in LABELS.items():
        v = criteria.value(k)
        if k == "support_dofs":
            label, v = "fixed directions", ", ".join(AXES[d - 1] for d in v)
        lines.append(f"  {label}{mark[k]}: {v if isinstance(v, str) else json.dumps(v)}")
        if k == "material" and v not in BUILT_IN and v in MATERIALS:
            lines.append(f"    not a built-in material, check these values: {describe_material(v)}")
    if criteria.not_tested:
        lines.append(f"  NOT tested (only the static load is): {', '.join(criteria.not_tested)}")
    return "\n".join(lines)


def _reply_from(ask, prompt, on_eof):
    try:
        return ask(prompt).strip()
    except EOFError:
        return on_eof


def ask_assumed(criteria, ask=input):
    """Active mode: show each assumed value. Returns what the user typed; Enter accepts a value."""
    answers = []
    for field in criteria.assumed():
        label = LABELS[field]
        text = _reply_from(ask, f"\n{label}, assumed: {json.dumps(criteria.value(field))}\n"
                                "  Enter to accept, or type your own: ", "")
        if text:
            answers.append(f"{label}: {text}")
    return answers


def prepare(request, n=DEFAULT_DESIGNS, *, active=False, approve=True, new_materials=False, ask=input, say=print,
            profile=None, seed=None):
    """Request to approved jobs: (Criteria, [JobSpec]), or None when the user aborts at approval.

    active: ask about every assumed value. approve: show the plan and wait: Enter launches, "q" aborts, anything
    else is a change, after which the criteria and designs are redone and shown again. Raises Unsupported when
    the request needs a test that cannot be run, and PlannerError when the model gives no usable answer."""
    new = {"new_materials": new_materials}
    criteria = understand(request, profile=profile, seed=seed, **new)
    answers = []
    if active:
        answers = ask_assumed(criteria, ask)
        if answers:
            criteria = understand(request, answers, criteria, profile=profile, seed=seed, **new)
    notes = []
    while True:
        jobs = jobs_from(criteria, plan(criteria, n, notes, profile=profile, seed=seed))
        material = criteria.value("material")
        unchecked = material not in BUILT_IN and material not in saved_materials()
        if not approve:
            if unchecked:                    # a model's material values are never used without a yes
                say(f"\n{material} is not a known material: {describe_material(material)}")
                if _reply_from(ask, "Use these values? [y/N]: ", "n").lower() not in ("y", "yes"):
                    return None
                save_material(material)
            return criteria, jobs
        say("\n" + describe(criteria))
        text = _reply_from(ask, "\nEnter to launch, q to abort, or type a change: ", "q")
        if not text:
            if unchecked:
                save_material(material)      # approved with the plan
            return criteria, jobs
        if text.lower() == "q":
            return None
        notes.append(text)
        criteria = understand(request, answers + notes, criteria, profile=profile, seed=seed)
