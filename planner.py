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

from pydantic import BaseModel, Field

import llm
from schemas import Brief, BriefFields, JobSpec, PlanItem, Requirements, Strict, Tagged
from sim_job import MATERIALS

ATTEMPTS = 2                      # one answer, and one correction if code rejects it
DEFAULT_DESIGNS = 4
LIMITS = {"intent": 200, "prompt": 1500, "setup_prompt": 600}      # characters
AXES = "xyz"

LABELS = {
    "envelope": "envelope (mm)", "interfaces": "interfaces", "keep_out": "keep-out boxes", "load": "load [fx, fy, fz] (N)",
    "material": "material", "max_disp_mm": "maximum deflection (mm)", "max_mass_g": "maximum mass (g)",
    "min_safety_factor": "minimum safety factor", "priorities": "priorities", "support_dofs": "fixed directions (1=x 2=y 3=z)",
}

CRITERIA_SYSTEM = """You turn a request for a mechanical part into the criteria it will be designed and tested against.
The only test available is ONE linear static analysis: some faces of the part are held, and one total force
vector acts on other faces. Results: deflection, stress, safety factor against yield, and mass.

A request may be short and vague, for example only the kind of part and the weight it must hold. Do not refuse it:
fill in everything else from the part's function and mark it "assumed". Where this kind of object has real examples,
base every assumed value on them: the size, mass, load, material and mounting that a real one has (an earbud case is
a palm-sized shell of a few tens of grams; a chair seat is about 450 mm high). Where it has none, choose values that
make sense in the real world for what the part does. A weight the part supports is one static force
straight down (1 lb = 4.448 N, 1 kg = 9.81 N).

Copy every value the request gives without changing it and mark it "stated". Putting the request's words into the
JSON format keeps a value "stated": "3000 N straight down" becomes the load [0, 0, -3000], "2 kN" becomes 2000 and
"6061 aluminum" becomes aluminum_6061. Mark a value "assumed" when you had to guess or calculate any part of it
(for example a mass in kg turned into a force in N). For every value the request does not give, choose a sensible
one from the part's function and mark it "assumed".

Check that your numbers fit together: every hole and face lies inside the envelope, with at least one hole diameter
of material between a hole's edge and the outside. Change only "assumed" values to make them fit.

Units are mm, N, MPa and grams.

The load is "stated" when the request gives its size in N or kN and its direction in any wording, such as
"straight down" or "pulling away from the wall": writing that as [fx, fy, fz] is not working it out. It is
"assumed" if you had to guess either one.

Return only one JSON object. The keys marked * hold {"value": ..., "source": "stated" or "assumed"}.
  frame                a string, not tagged: where the coordinate system sits and which way is up. If the request
                       describes it, copy that wording.
  envelope *           {"x": [min, max], "y": [min, max], "z": [min, max]}
  interfaces *         string: every mounting and load feature, with sizes and positions
  keep_out *           list of {"x": [min, max], "y": [min, max], "z": [min, max]}, may be empty
  load *               [fx, fy, fz] total force in N
  material *           one of: """ + ", ".join(MATERIALS) + """
  max_disp_mm *        number
  max_mass_g *         number
  min_safety_factor *  number
  priorities *         {"mass": weight, "stiffness": weight}, weights sum to 1
  support_dofs *       directions in which the held faces cannot move: 1=x, 2=y, 3=z. Use [1, 2, 3] unless the
                       request says the part can slide.
  unsupported          list of strings, not tagged. A test the request itself ASKS for that this one static analysis
                       cannot run: vibration or natural frequency, impact, fatigue or cycle life, heat or temperature,
                       torque or an applied moment, pressure, buckling, more than one load case, or a material the
                       request names that is not in the list above. Any entry stops the run, so leave it empty unless
                       the request's own words ask for it: a weight that hangs from or rests on the part is a static
                       force. Wishes about looks or manufacturing do not belong here.
  not_tested           list of strings, not tagged: other checks a real part like this would normally need that the
                       request does not ask for (for a chair: fatigue, impact, tipping). They are shown to the user
                       and do not stop the run."""

PLAN_SYSTEM = """You plan the designs of a mechanical part. The criteria are fixed: do not change, relax or contradict
any of them. You write instructions for two other models. Each sees the criteria and only what you write for it.

- The CAD model writes a CadQuery script for one solid part. It gets "intent" (one line: the design idea) and
  "prompt" (how to build it). It is a small local model, so ask for simple geometry made of boxes, extruded
  profiles, cylinders and holes. No fillets, shells, lofts or sweeps.
- The setup model sees the finished part only as a table of faces, and picks the faces that are held and the faces
  the force acts on. "setup_prompt" tells it which features of this design are the mounting and load interfaces and
  which similar-looking features (other holes, other flat faces) are not. Do not give face numbers: they do not
  exist yet.

The part has to make sense as a real object. If the request names a kind of object that has real examples (an earbud
case, a chair, a wall bracket), resemble them: start every "prompt" by naming the object and saying what a real one
looks like (overall shape, proportions, characteristic features), ask for that overall form built from the simple
geometry above (stepped boxes and cylinders stand in for curved forms), and keep every design recognisable as that
kind of object: the designs differ in how it is built, not in what it is. If the request describes a part with no
familiar real example (a custom fixture, an abstract load-carrying part), do not invent a look-alike; just make the
form plausible for its function, with sensible proportions, a clear load path, and nothing there for no reason.
Either way, do not ask for shapes no real maker would produce: needle-thin
pins or spikes, knife-edge slivers, walls or ribs far thinner than the rest of the part, pieces that taper to a
point, pieces held on by a thin edge or a point, or tilted pieces whose ends poke through the floor or past the
envelope.

Make the designs differ in structural approach, not only in dimensions.
Each design has: intent (at most 200 characters), prompt (at most 1500), setup_prompt (at most 600),
param_ranges (a few named dimensions in mm: {"name", "min", "max"}) and parent_ids (always [])."""


class CriteriaReply(BriefFields):
    """What the intake call returns: the tagged brief fields plus what the planner now also decides."""
    frame: str
    support_dofs: Tagged[list[int]]
    unsupported: list[str]
    not_tested: list[str] = []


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
                {"role": "user", "content": f"That reply was not accepted: {problem}\n"
                                            "Return the complete corrected JSON object."}]
    raise PlannerError(f"no usable answer for role {role!r} after {ATTEMPTS} tries: {problem}")


# ---------------- call 1: criteria ----------------
def understand(request, answers=(), previous=None, *, profile=None, seed=None):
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
        needs = [str(x).strip() for x in (obj.get("unsupported") or []) if str(x).strip()]
        if needs:                            # checked first: such a request may not fill the other fields sensibly
            raise Unsupported(needs)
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

    return _ask_model("intake", CRITERIA_SYSTEM, "\n".join(user), CriteriaReply, check, profile=profile, seed=seed,
                      temperature=0.2)


# ---------------- call 2: designs ----------------
def criteria_text(criteria):
    """The locked criteria as the planner reads them."""
    out = Requirements.from_brief(criteria.brief).model_dump()
    out["fixed_directions"] = [AXES[d - 1] for d in criteria.support_dofs.value]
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


def plan(criteria, n=DEFAULT_DESIGNS, notes=(), *, profile=None, seed=None):
    """n PlanItems for the criteria. notes: what the user asked to change when shown an earlier plan."""
    if n < 1:
        raise ValueError("n must be at least 1")
    user = ["The user's request:", criteria.brief.request, "", "Criteria:", criteria_text(criteria), "",
            f"Write exactly {n} designs."]
    if notes:
        user += ["", "The user asked for these changes:"] + [f"- {x}" for x in notes]
    return _ask_model("planner", PLAN_SYSTEM, "\n".join(user), PlanReply, lambda obj: _check_plan(obj, n, []),
                      profile=profile, seed=seed)


def another(criteria, history, advice=None, *, profile=None, seed=None, timeout_s=None):
    """One more design. history: one dict per earlier design (design, intent, state, and its results against the
    limits or how it failed). advice: the controller's note on what to try."""
    used = [h.get("intent", "") for h in history]
    user = ["The user's request:", criteria.brief.request, "", "Criteria:", criteria_text(criteria), "",
            "Designs so far:", json.dumps(history), "",
            "Write exactly 1 new design whose idea differs from all of these. Learn from their results."]
    if advice:
        user += ["", f"Advice from the campaign controller: {advice}"]
    return _ask_model("planner", PLAN_SYSTEM, "\n".join(user), PlanReply, lambda obj: _check_plan(obj, 1, used)[0],
                      profile=profile, seed=seed, timeout_s=timeout_s)


def variant_planner(criteria, *, profile=None, timeout_s=90):
    """The function run_campaign(variant_planner=...) takes: (history, advice) -> PlanItem."""
    return lambda history, advice: another(criteria, history, advice, profile=profile, timeout_s=timeout_s)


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


def prepare(request, n=DEFAULT_DESIGNS, *, active=False, approve=True, ask=input, say=print, profile=None, seed=None):
    """Request to approved jobs: (Criteria, [JobSpec]), or None when the user aborts at approval.

    active: ask about every assumed value. approve: show the plan and wait: Enter launches, "q" aborts, anything
    else is a change, after which the criteria and designs are redone and shown again. Raises Unsupported when
    the request needs a test that cannot be run, and PlannerError when the model gives no usable answer."""
    criteria = understand(request, profile=profile, seed=seed)
    answers = []
    if active:
        answers = ask_assumed(criteria, ask)
        if answers:
            criteria = understand(request, answers, criteria, profile=profile, seed=seed)
    notes = []
    while True:
        jobs = jobs_from(criteria, plan(criteria, n, notes, profile=profile, seed=seed))
        if not approve:
            return criteria, jobs
        say("\n" + describe(criteria))
        text = _reply_from(ask, "\nEnter to launch, q to abort, or type a change: ", "q")
        if not text:
            return criteria, jobs
        if text.lower() == "q":
            return None
        notes.append(text)
        criteria = understand(request, answers + notes, criteria, profile=profile, seed=seed)
