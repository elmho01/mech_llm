"""The planner agent. It turns a request into criteria, then into one job spec per design.

    criteria, jobs = prepare("I need a bracket that ...", n=4)       # None if the user aborts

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
import pathlib
import textwrap
from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, Field

from core import llm
from core import loading
from core import runlog
from core.schemas import Brief, BriefFields, JobSpec, PlanItem, Requirements, Strict, Tagged, load_point_text

ATTEMPTS = 2                      # one answer, and one correction if code rejects it
DEFAULT_DESIGNS = 4               # designs per round when -n is not given
LIMITS = {"intent": 200, "prompt": 1500, "setup_prompt": 600}      # characters; also written into the prompt
ACCEPTED = {"setup_prompt": 900}  # code takes a reply up to here: a slightly long one is not worth failing a round
MASS_MARGIN = 1.1                 # the box list is an estimate: the CAD mass check is the real one
AXES = "xyz"

LABELS = {
    "envelope": "envelope (mm)", "interfaces": "interfaces", "keep_out": "keep-out boxes", "load": "load [fx, fy, fz] (N)",
    "material": "material", "max_disp_mm": "maximum deflection (mm)", "max_mass_g": "maximum mass (g)",
    "min_safety_factor": "minimum safety factor", "priorities": "priorities", "support_dofs": "fixed directions (1=x 2=y 3=z)",
}

CRITERIA_SYSTEM = loading.fill(loading.prompt("intake", "system"), materials=", ".join(loading.MATERIALS))

MAX_QUESTIONS = 4                                   # --active asks at most this many, in one go
NOT_ASKED = ("keep_out", "support_dofs")            # no request states these, so the user is not asked
QUESTIONS_SYSTEM = loading.fill(loading.prompt("intake", "questions"), most=MAX_QUESTIONS)

PLAN_SYSTEM = loading.fill(loading.prompt("planner", "system"), intent_max=LIMITS["intent"],
                           prompt_max=LIMITS["prompt"], setup_prompt_max=LIMITS["setup_prompt"])


# what a model writes in "unsupported" when it means there is nothing; not a reason to refuse
NOTHING = ("", "none", "n/a", "na", "nothing", "no", "null")


class CriteriaReply(BriefFields):
    """What the intake call returns: the tagged brief fields plus what the planner now also decides."""
    frame: str
    load_point: list[Optional[float]]
    support_dofs: Tagged[list[int]]
    unsupported: list[str]
    not_tested: list[str] = []


class Part(Strict):
    name: str
    size_mm: list[float]     # [x, y, z]
    count: int               # how many; negative: material removed (a hole, a cut-out)


class DesignReply(PlanItem):
    boxes: list[Part]                       # for the mass estimate only: not part of the job
    setup_prompt: str = Field(...)          # required from the planner (hand-written jobs may leave it empty)


class PlanReply(Strict):
    designs: list[DesignReply]


class Question(Strict):
    field: str               # the criterion the question is about
    question: str


class QuestionsReply(Strict):
    questions: list[Question]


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
        out = {"frame": self.brief.frame, "load_point": self.brief.load_point}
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


def _ask_model(role, system, user, schema, check, *, seed=None, temperature=0.4, timeout_s=None):
    """One model answer that passes `check`, with one correction round."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    problem = None
    for _ in range(ATTEMPTS):
        reply = llm.complete(role, messages, seed=seed, temperature=temperature, schema=schema,
                             timeout_s=timeout_s)
        try:
            return check(reply.json())
        except ValueError as e:              # bad JSON, a schema error, or one of the checks
            problem = str(e)[:800]
            runlog.write("reply_rejected", role=role, problem=problem)
            messages = messages + [
                {"role": "assistant", "content": reply.text or "(empty reply)"},
                {"role": "user", "content": loading.fill(loading.prompt("planner", "correction"),
                                                         problem=problem)}]
    raise PlannerError(f"no usable answer for role {role!r} after {ATTEMPTS} tries: {problem}")


# ---------------- call 1: criteria ----------------
def understand(request, answers=(), previous=None, *, seed=None):
    """The criteria of a request. answers: the user's replies and change requests. previous: the criteria of the
    last round, whose values are kept unless an answer changes them. Raises Unsupported or PlannerError."""
    if not request.strip():
        raise ValueError("the request is empty")
    user = ["Request:", request.strip()]
    if previous is not None:
        user += ["", "Criteria of the last round. Keep every value that the answers below do not change:",
                 json.dumps(previous.as_dict())]
    if answers:
        user += ["", 'The user\'s answers (a value taken from them is "stated"):'] + [f"- {a}" for a in answers]

    def check(obj):
        if not isinstance(obj, dict):
            raise ValueError("the reply is not a JSON object")
        listed = obj.get("unsupported") or []
        listed = [listed] if isinstance(listed, str) else listed
        needs = [x for x in (str(x).strip() for x in listed) if x.lower().strip(" .") not in NOTHING]
        if needs:                            # checked first: such a request may not fill the other fields sensibly
            raise Unsupported(needs)
        if "unsupported" in obj:             # a reply without the key is still rejected below
            obj = dict(obj, unsupported=[])
        reply = CriteriaReply.model_validate(obj)
        dofs = reply.support_dofs.value
        if not dofs or not set(dofs) <= {1, 2, 3} or len(set(dofs)) != len(dofs):
            raise ValueError("support_dofs must be a non-empty subset of 1, 2, 3 without repeats")
        if not reply.frame.strip():
            raise ValueError("frame is empty")
        point, box = reply.load_point, reply.envelope.value
        if all(v is None for v in point):
            point = []
        elif len(point) != 3:
            raise ValueError("load_point must be [x, y, z] or []")
        if any(v is not None and not lo - 0.5 <= v <= hi + 0.5 for v, (lo, hi) in zip(point, (box.x, box.y, box.z))):
            raise ValueError("load_point is outside the envelope")
        brief = Brief(**reply.model_dump(include=set(BriefFields.model_fields)), request=request.strip(),
                      frame=reply.frame.strip(), load_point=point)
        return Criteria(brief, Tagged[list[int]](value=sorted(dofs), source=reply.support_dofs.source),
                        tuple(x.strip() for x in reply.not_tested if x.strip()))

    return _ask_model("intake", CRITERIA_SYSTEM, "\n".join(user), CriteriaReply, check, seed=seed,
                      temperature=0.2)


# ---------------- call 2: designs ----------------
def criteria_text(criteria):
    """The locked criteria as the planner reads them."""
    out = Requirements.from_brief(criteria.brief).model_dump()
    out["fixed_directions"] = [AXES[d - 1] for d in criteria.support_dofs.value]
    out["material_properties"] = loading.describe_material(criteria.value("material"))
    return json.dumps(out)


def _planned_mass(boxes, material):
    """Grams of the listed boxes. Overlaps are counted twice."""
    volume = 0.0
    for b in boxes:
        if len(b.size_mm) != 3 or min(b.size_mm) <= 0:
            raise ValueError(f"size_mm of {b.name!r} must be three positive numbers")
        volume += b.count * b.size_mm[0] * b.size_mm[1] * b.size_mm[2]
    return volume * loading.MATERIALS[material]["density_t_mm3"] * 1e6


def _mass_check(criteria):
    """What _check_plan uses to reject overweight plans. Only the first reply is checked, so a planner that stays
    over the limit does not fail the run: the CAD mass check still applies."""
    limit, material = criteria.value("max_mass_g"), criteria.value("material")
    replies = []

    def check(design):
        if len(replies) > 1 or not limit:      # the correction is accepted
            return
        mass = _planned_mass(design.boxes, material)
        if mass > MASS_MARGIN * limit:
            raise ValueError(f"the boxes of {design.intent[:60]!r} weigh {mass:.0f} g of {material} and the limit is "
                             f"{limit:g} g: make the sections smaller, in both boxes and prompt")
    return replies, check


def _check_plan(obj, n, used, mass=None):
    reply = PlanReply.model_validate(obj)
    if len(reply.designs) != n:
        raise ValueError(f"{len(reply.designs)} designs, expected exactly {n}")
    seen = {_key(x) for x in used}
    items = []
    if mass:
        mass[0].append(1)                            # one more reply has reached the mass check
    for d in reply.designs:
        text = {}
        for name, limit in LIMITS.items():
            text[name] = getattr(d, name).strip()
            if not text[name]:
                raise ValueError(f"{name} is empty")
            if name == "intent":                     # one line about the design: not worth asking again for
                text[name] = textwrap.shorten(text[name], limit, placeholder="...")
            if len(text[name]) > ACCEPTED.get(name, limit):
                raise ValueError(f"{name} is {len(text[name])} characters, at most {limit}")
        if _key(text["intent"]) in seen:
            raise ValueError(f"the intent {text['intent']!r} is already used: every design needs its own idea")
        seen.add(_key(text["intent"]))
        if mass:
            mass[1](d)
        items.append(PlanItem(param_ranges=d.param_ranges, parent_ids=[], **text))
    return items


def plan(criteria, n=DEFAULT_DESIGNS, notes=(), *, feedback=None, history=None, seed=None):
    """n PlanItems for the criteria. notes: what the user asked to change when shown an earlier plan.
    feedback, history: for a later round of a session, the evolution agent's feedback and the earlier designs."""
    if n < 1:
        raise ValueError("n must be at least 1")
    user = ["The user's request:", criteria.brief.request, "", "Criteria:", criteria_text(criteria), "",
            loading.fill(loading.prompt("planner", "all_designs"), n=n)]
    if history:
        user += ["", "Designs of the earlier rounds:", json.dumps(history)]
    if feedback:
        user += ["", loading.prompt("planner", "follow_feedback"), feedback]
    if notes:
        user += ["", "The user asked for these changes:"] + [f"- {x}" for x in notes]
    mass = _mass_check(criteria)
    return _ask_model("planner", PLAN_SYSTEM, "\n".join(user), PlanReply, lambda obj: _check_plan(obj, n, [], mass),
                      seed=seed)


def another(criteria, history, advice=None, *, feedback=None, seed=None, timeout_s=None):
    """One more design. history: one dict per earlier design (design, intent, state, and its results against the
    limits or how it failed). advice: the controller's note on what to try."""
    used = [h.get("intent", "") for h in history]
    user = ["The user's request:", criteria.brief.request, "", "Criteria:", criteria_text(criteria), "",
            "Designs so far:", json.dumps(history), "",
            loading.prompt("planner", "another_design")]
    if feedback:
        user += ["", "Feedback on the earlier rounds:", feedback]
    if advice:
        user += ["", f"Advice from the campaign controller: {advice}"]
    mass = _mass_check(criteria)
    return _ask_model("planner", PLAN_SYSTEM, "\n".join(user), PlanReply,
                      lambda obj: _check_plan(obj, 1, used, mass)[0], seed=seed, timeout_s=timeout_s)


def variant_planner(criteria, *, timeout_s=90, feedback=None):
    """The function a round takes as variant_planner: (history, advice) -> PlanItem."""
    return lambda history, advice: another(criteria, history, advice, feedback=feedback,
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
        if k == "load" and criteria.brief.load_point:
            lines.append(f"  load position (mm): {load_point_text(criteria.brief.load_point)}")
    if criteria.not_tested:
        lines.append(f"  NOT tested (only the static load is): {', '.join(criteria.not_tested)}")
    return "\n".join(lines)


def _reply_from(ask, prompt, on_eof):
    try:
        return ask(prompt).strip()
    except EOFError:
        return on_eof


def with_answers(criteria, answers):
    """The criteria with the user's replies to --active added to the request text: what no criterion can hold still
    reaches the planner (every round and variant), the evolution agent and the picture reviewer."""
    text = "\n".join(line for a in answers for line in a.splitlines() if line.strip() and not line.startswith("(Keep"))
    if not text:
        return criteria
    brief = criteria.brief.model_copy(
        update={"request": f"{criteria.brief.request}\n\nQuestions put to the user, and the replies:\n{text}"})
    return Criteria(brief, criteria.support_dofs, criteria.not_tested)


def with_changes(criteria, changes):
    """The criteria with what the user typed at an approval added to the request text, so that later planner calls,
    the evolution agent and the picture reviewer still see it."""
    if not changes:
        return criteria
    text = "\n".join(f"- {c}" for c in changes)
    brief = criteria.brief.model_copy(update={"request": f"{criteria.brief.request}\n\nChanges the user typed "
                                              f"(a later one wins over an earlier one and over the request):\n{text}"})
    return Criteria(brief, criteria.support_dofs, criteria.not_tested)


def questions_for(criteria, *, seed=None):
    """The model's pick of the assumed values most worth asking about, as plain-language questions (Question: field, question)."""
    fields = [f for f in criteria.assumed() if f not in NOT_ASKED]
    if not fields:
        return []
    user = ["The user's request:", criteria.brief.request, "", f"Coordinate frame: {criteria.brief.frame}", "",
            "Assumed values:", json.dumps({f: criteria.value(f) for f in fields})]

    def check(obj):
        asked = QuestionsReply.model_validate(obj).questions
        if any(q.field not in fields for q in asked):
            raise ValueError(f"field must be one of {fields}")
        return [q for q in asked if q.question.strip()][:MAX_QUESTIONS]

    return _ask_model("intake", QUESTIONS_SYSTEM, "\n".join(user), QuestionsReply, check, seed=seed,
                      temperature=0.2)


def ask_assumed(criteria, ask=input, *, saved=None, seed=None):
    """--active: the most important questions, asked together and answered in one reply. Returns the answers for
    understand(), [] when everything is accepted.

    saved: a JSON file. If it exists its answers are used and nothing is asked. Otherwise what is answered now is
    written there, and the field of each question goes to <saved>.fields.json before asking, for a script that
    answers."""
    if saved and pathlib.Path(saved).exists():
        return json.loads(pathlib.Path(saved).read_text())
    questions = questions_for(criteria, seed=seed)
    if not questions:
        return []
    numbered = "\n".join(f"{i}. {' '.join(q.question.split())}" for i, q in enumerate(questions, 1))
    if saved:
        fields = pathlib.Path(saved).with_suffix(".fields.json")
        fields.parent.mkdir(parents=True, exist_ok=True)
        fields.write_text(json.dumps([q.field for q in questions]))
    reply = _reply_from(ask, f"\n{numbered}\n\nAnswer in one line, in any order, or leave blank to accept: ", None)
    if reply is None or reply.lower() in ("q", "stop"):          # nobody to ask, or stopped: nothing to save
        return []
    answers = [f"Asked:\n{numbered}\nReply: {reply}\n"
               "(Keep the assumed value for anything the reply does not answer.)"] if reply else []
    if saved:
        pathlib.Path(saved).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(saved).write_text(json.dumps(answers))
    return answers


def prepare(request, n=DEFAULT_DESIGNS, *, active=False, approve=True, ask=input, say=print,
            seed=None, answers_file=None):
    """Request to approved jobs: (Criteria, [JobSpec]), or None when the user aborts at approval.

    active: ask about the assumed values that matter most (ask_assumed). approve: show the plan and wait: Enter
    launches, "q" aborts, anything else is a change, after which the criteria and designs are redone and shown again.
    Raises Unsupported when the request needs a test that cannot be run, and PlannerError when the model gives no
    usable answer."""
    criteria = understand(request, seed=seed)
    answers = []
    if active:
        answers = ask_assumed(criteria, ask, saved=answers_file, seed=seed)
        if answers:
            criteria = understand(request, answers, criteria, seed=seed)
            criteria = with_answers(criteria, answers)
    notes = []
    while True:
        jobs = jobs_from(criteria, plan(criteria, n, notes, seed=seed))
        if not approve:
            return criteria, jobs
        say("\n" + describe(criteria))
        text = _reply_from(ask, "\nEnter to launch, q to abort, or type a change: ", "q")
        if not text:
            return criteria, jobs
        if text.lower() in ("q", "stop"):
            return None
        notes.append(text)
        criteria = understand(request, answers + notes, criteria, seed=seed)
        criteria = with_changes(with_answers(criteria, answers), notes)
