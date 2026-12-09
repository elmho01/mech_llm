"""Step 9: the parts of the LLM controller that need no AuCaM.

exec_campaign.StageController (modes "llm" and "mixed") calls these; nothing here imports AuCaM, reads a stage
record or calls a model, so every function can be tested with plain dictionaries.

  limits_from_job, brief_from_job     the limits and the brief the controller reads, from job.requirements
  rank_rows, goal_count, is_flagged   Step 8 scoring over one row per design (best-fidelity result)
  build_snapshot, snapshot_text       what the model reads at a decision point
  SYSTEM_PROMPT, ReplyIn, StartIn     what the model is told and the shape of its answer
  parse_reply, parse_start            the answer, as plain dictionaries, or an error text
  validate_actions, legal_actions     which actions code will accept now (a pure function of `view`)
  compose_hint, variant_hint          the hint texts: facts from code, the model adds only a short note

A "row" is one design: {design_id, state, status ("success" when it has a solve result), fidelity, metrics (the
ResultRecord metrics, field names as in schemas.Metrics), discarded, warnings (a count), parent}.

A "view" is the state validation needs: {kind ("failure", "solve", "idle"), trigger (design_id or None), ended,
n_designs, budget_left, caps {rerun_cap, refine_cap, design_token_cap, max_designs}, bounds, designs {design_id:
{state, solved, discarded, terminal, deciding, inflight, has_design, has_choice, reruns, refines, local_tokens}}}.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, ValidationError

import scoring as S

CONFIG_PATH = pathlib.Path(__file__).parent / "scoring_config.json"
MAX_ACTIONS = 4
MAX_ADVICE = 400
MAX_WHY = 200
MAX_MESSAGE = 400                   # the model's reply to an operator message
FIX_MAX_VIOLATION = 0.30            # a solved design that misses by up to this much (summed, as a fraction of the
                                    # limits) is shown as a fix candidate; 0.30 is a starting value, not tuned
FIDELITY_RANK = {"coarse": 0, "medium": 1, "fine": 2}
INT_SETTINGS = ("design_attempts", "setup_attempts", "seed", "timeout_s", "solver_threads")
UNITS = {"mass": "g", "displacement": "mm", "stiffness": "N/mm", "safety_factor": ""}

# Starting values, not tuned. value_table.json "bounds" and "controller" and "goal" override them key by key.
DEFAULT_BOUNDS = {
    "design_attempts": [1, 2], "design_temperature": [0.0, 1.0],
    "setup_attempts": [1, 2], "setup_temperature": [0.0, 1.0],
    "seed": [0, 2147483647], "timeout_s": [60, 600], "solver_threads": [1, 8],
}
DEFAULT_CONTROLLER = {
    "decide_timeout_s": 45, "max_decisions": 300, "max_designs": 50,
    "plan_timeout_s": 90, "plan_failure_cap": 3,       # step 10: the planner call for a fresh variant
    "refine_cap": 2, "fix_cap": 2, "idle_cooldown_s": 60,
    "llm_control": False,     # llm mode: the model also starts the launches, and the caps on it are lifted
    "mixed_routine": ["design:*", "setup:invalid_choice", "*:llm_error", "*:timeout"],
}
DEFAULT_GOAL = {"feasible_designs": 3}


def clean(block):
    """A value-table block without its _note style keys."""
    return {k: v for k, v in (block or {}).items() if not str(k).startswith("_")}


# ---------------- the brief and the limits ----------------
def limits_from_job(job):
    """The limits the controller scores against. Until Step 10 carries them in the job spec they come from the
    requirements, so a hint cannot change them."""
    r = job.requirements
    return S.default_limits(max_displacement=r.max_disp_mm, max_mass=r.max_mass_g, min_safety_factor=r.min_safety_factor)


def brief_from_job(job):
    r = job.requirements
    return {"material": r.material, "load_n": list(r.load), "max_disp_mm": r.max_disp_mm, "max_mass_g": r.max_mass_g,
            "min_safety_factor": r.min_safety_factor, "priorities": r.priorities.model_dump()}


def objectives_from_config(path=CONFIG_PATH):
    """(objectives, Tchebycheff bounds) from scoring_config.json. The limits in that file are not used here."""
    cfg = S.load_config(str(path))
    return cfg.objectives, (cfg.bounds or None)


# ---------------- the model's answer ----------------
class SettingsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    design_attempts: Optional[int] = None
    design_temperature: Optional[float] = None
    setup_attempts: Optional[int] = None
    setup_temperature: Optional[float] = None
    seed: Optional[int] = None
    fidelity: Optional[Literal["coarse", "medium", "fine"]] = None
    timeout_s: Optional[int] = None
    solver_threads: Optional[int] = None


class ActionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["keep", "rerun", "refine", "launch_variant", "cancel", "stop"]
    design_id: Optional[str] = None       # keep, rerun, refine, cancel
    # mode must stay ahead of parent_id: the model fills the reply in this order, writes the mode first and, with
    # parent_id listed before it, never added the parent (every fix in the first real runs was rejected)
    mode: Optional[Literal["fresh", "from_parent"]] = None      # launch_variant
    parent_id: Optional[str] = None       # launch_variant: the design to fix (from_parent) or to copy the brief of (fresh)
    from_stage: Optional[Literal["design", "setup", "solve"]] = None     # rerun ("solve": llm_control only)
    advice: Optional[str] = None          # a short note for the next design or setup model call
    settings: Optional[SettingsIn] = None
    priority: Optional[Literal["high", "normal", "low"]] = None
    why: str = ""


class ReplyIn(BaseModel):
    """The answer at a decision point. Sent as the response schema."""
    model_config = ConfigDict(extra="forbid")
    actions: list[ActionIn]
    message: Optional[str] = None         # a short answer to an operator message, shown in the operator's terminal


class DefaultsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    design: Optional[SettingsIn] = None
    setup: Optional[SettingsIn] = None
    solve: Optional[SettingsIn] = None


class StartIn(BaseModel):
    """The answer at the start of a campaign in llm mode: first-launch settings per stage."""
    model_config = ConfigDict(extra="forbid")
    defaults: DefaultsIn
    why: str = ""


SYSTEM_PROMPT = """You are the controller of an automated design-and-simulation campaign for mechanical parts. The operator fixed the problem: requirements, limits, checks and compute budget. You choose how the work goes on: which design to retry, refine, vary or discard, and with which run settings. You cannot change the requirements, the limits, the checks or the budget.

How the campaign runs
- A design goes through three launches: design (a local model writes a CadQuery script), setup (a local model picks the support and load faces), solve (mesh, matrix assembly, linear solve, metrics). Design and setup run on the GPU, at most resources.gpu_slots at a time; more waiting launches only queue. A solve meshes and assembles on the CPU and runs its linear solve on the same GPU. How many solves run at once follows the GPU memory that is free, up to resources.parallel.solve; the others queue. resources.usage is the live reading (free memory, busy percent, models loaded, how many more solves would fit): use it to judge whether more work would start now or only wait. Measured solve times, meshing not included: about 4 s at 24,000 nodes, 10 s at 121,000 and 22 s at 282,000; about 35 s for the largest of these while a local model is generating. A solve claims solver_threads CPU cores for the assembly. Do not set solver_threads: the operator's default is used. Set it only when an operator message asks for a number.
- The campaign ends when enough designs meet every limit (goal.feasible_designs_needed) or the compute budget runs out (budget lists the limits, cloud dollars included: your own calls count). Unused compute is wasted: when a resource is idle, use it unless nothing worthwhile remains. You may use stop only when the operator typed a message that asks for it.
- You are called at decision points: a stage failed, a solve finished, a resource went idle, the operator typed a message, or the campaign started. The routine next launch (design to setup to solve) happens without you.
- Every design is ranked by its best-fidelity result. The fidelity is shown next to each score. Coarse numbers are provisional: a refine at a higher fidelity can change them.

Operator messages: the operator can type to you during the run. They appear under "operator_messages" (newest last) at the decision where they arrive and stay in later states, so keep following them (for example a priority such as "favour low mass", or "drop design X"). Decide what to do from the message: answer it, act on it with the actions above, or both. Put a short answer for the operator (at most 400 characters) in "message". Do not stop or cancel unless the operator asked.

Reply with one JSON object {"actions": [...], "message": "..."}; "message" is optional. At most 4 actions. An empty list means do nothing. Each action has "action" and "why" (one line, at most 200 characters). Use only the actions listed under "legal" in the state.
- keep: design_id. The solve result stands (only right after that design's solve).
- rerun: design_id, from_stage ("design" or "setup"), advice, optional settings. Retry a failed design. Code builds the retry text from the failure; "advice" (at most 400 characters) is one short note on what to do differently.
- refine: design_id, optional settings (fidelity, timeout_s, solver_threads). Solve the same design and the same faces again. No model call. Use it to confirm a promising coarse result at a finer fidelity.
- launch_variant: mode "fresh" or "from_parent", optional advice and settings. "fresh" tries a new variant: the same requirements, a new seed, no parent script; advice may steer the approach. Give a "fresh" one a parent_id to try that design's own instructions again (the new design is named after it); leave parent_id out for a different idea. "from_parent" (needs parent_id, a solved design: write it right after mode) fixes an existing model: the Builder gets the parent's script, its limit gaps and your advice. Use it when a solved design misses a limit by a little: "fix_candidates" in the state lists such designs (what each misses and what it has to spare).
- cancel: design_id. Discard the design. A solved design keeps its result on record but is not ranked, refined or used as a parent.
- stop: only at an operator message decision. No new launches; running stages finish and every design returns its best result.
- A launch_variant is legal only when a GPU slot is free (a new design would only wait in the queue otherwise), except when the operator asks for one. "from_parent" is listed under "legal" only when a solved design exists: never use it without a parent_id from that list.
- Prefer a fix to a fresh variant. When "fix_candidates" is not empty and "from_parent" is legal, launch from_parent on the first candidate and say in "advice" which way to change the geometry, using what the design has to spare (for example: it misses displacement by 17% with 8 g of mass and a large safety-factor margin spare, so move material to where it adds stiffness). A fresh variant is for when there is no candidate, or when fixes of the candidates have already failed (designs whose "parent" is that design). A design can have at most 2 fixes (the code refuses more).
- Under "designs", "failed_resolve" shows a design's re-solves that failed since its last good solve (how often, and the last one's fidelity and error): check it before you refine.
Optional on every launching action: priority "high", "normal" or "low", and settings inside "setting_bounds". Leave settings out to use the defaults.

Reading the state
- A stage "success" means the simulation ran, not that the design meets the limits. Check "limits_report" and "scores".
- A wrong but legal face choice can still succeed. Warnings and setup doubts are reasons to distrust the metrics.
- A rerun can recover by making a much simpler part. A repeated script or a repeated face choice is stopped by code.
- The envelope and keep-out boxes are not checked by the simulation.
- The spend of a stage that is still running is not known yet.
- Estimates from earlier runs, not measured for this campaign: a coarse solve takes seconds to a minute; solved meshes up to about 175,000 nodes took about 150 s. A mesh has no node limit, but a very large one can run out of GPU memory or pass the solve's time limits. A design call takes tens of seconds on the local model.

The closer a design is to meeting every limit, the more speed matters: fix or confirm it with priority "high" before spending a launch on a new idea.

Be economical: prefer a few well-chosen actions to many. Use "advice" for what the next attempt should do, never for the failing script itself."""


# ---------------- llm_control: the model decides ----------------
class ScheduleIn(BaseModel):
    """Which waiting launches start now."""
    model_config = ConfigDict(extra="forbid")
    start: list[str]
    start_on_cpu: list[str] = []          # waiting solves to start now with CalculiX instead of on the GPU
    why: str = ""


SCHEDULE_PROMPT = """You decide which waiting launches of a design-and-simulation campaign start now. A launch you start runs at once. One limit is fixed: at most local_model_limit design and setup launches together can run; list the ones to start first in the order you want. A solve should not wait: it runs on the GPU if the card has memory for it, otherwise on the CPU.

What the GPU does is your decision. Put a solution that is close to the goal ahead of a new design.
- "closest_result" on a waiting launch is how far its design, or the design it fixes, was from the limits at its last solve: worst_miss_pct 0 means every limit is met, null means nothing is solved yet.
- For a close one: list its launch first, put its solve in "start" (GPU), and you may leave a new design out for now so that it gets the card.

Facts about the machine and the launches:
- design and setup call the local model cad_llm. While loaded it holds about 21,000 MB of the 24,576 MB GPU, whether it is generating or not. "running" shows what already uses a place under local_model_limit.
- a solve meshes on one CPU core, assembles on solver_threads cores, then solves on the same GPU or on the CPU. It needs about 400 MB plus 5 MB per 1000 mesh nodes of GPU memory (about 500 MB at 24,000 nodes, 1,000 at 121,000, 1,800 at 282,000). The mesh size is only known after meshing; fidelity and an earlier mesh of the same design are your clues.
- a solve that runs out of GPU memory fails, and you are then asked what to do about it.
- a solve on the GPU slows a generating local model (about 97 to 60 tokens/s, measured with a 282,000 node solve).
- a waiting solve can run on the CPU with CalculiX instead: put its id in "start_on_cpu", not in "start". It takes solver_threads of the cpu_cores and no GPU memory, and gives the same results. It is much slower on large meshes. Measured with 4 solver threads, meshing not included: about 5 s at 24,000 nodes, 20 s at 60,000, 35 s at 121,000 and 400 s at 282,000 (on the GPU: 4, 6, 10 and 22 s). It fails if it passes the solve's timeout_s. A mesh over 150,000 nodes is never solved on the CPU: it waits for GPU memory instead, even if you put it in "start_on_cpu". Use "start_on_cpu" when the GPU has no room, a GPU solve of the design failed ("gpu_failed_before"), or you want the GPU for something closer to the goal.
- a waiting solve does not stay queued: one you leave out of both lists starts anyway, on the GPU if there is room. One you put in "start" runs on the CPU if the card has no room.
- a launch is cancelled when it passes its limit in launch_limits (cpu_hours, gpu_hours), waiting included.

Read "gpu" (the live reading) and "running". Reply with one JSON object {"start": [ids from "waiting"], "start_on_cpu": [ids of waiting solves], "why": "one line"}. Both lists empty means no design or setup starts now; you are asked again when something changes."""


def _replace(text, first, last, new):
    """text with the span from `first` through `last` replaced by `new`."""
    a = text.index(first)
    b = text.index(last, a) + len(last)
    return text[:a] + new + text[b:]


def system_prompt(free=False):
    """The controller's system prompt. free (llm_control): without the scheduling rules and caps."""
    if not free:
        return SYSTEM_PROMPT
    p = _replace(SYSTEM_PROMPT, "Design and setup run on the GPU", "when an operator message asks for a number.",
                 "Design and setup call a local model that holds most of the GPU memory while loaded; at most "
                 "resources.local_model_limit design and setup launches run at once. A solve meshes on the CPU, assembles on "
                 "solver_threads CPU cores and solves on the same GPU. You also decide when each queued launch starts "
                 "(you are asked separately). resources.usage is the live GPU reading. Measured solve times, meshing "
                 "not included: about 4 s at 24,000 nodes, 10 s at 121,000 and 22 s at 282,000. A solve that runs out "
                 "of GPU memory fails; you can run it again. When a solve starts it can also be sent to the CPU "
                 "(CalculiX), which is slower on large meshes.")
    p = _replace(p, 'from_stage ("design" or "setup")', 'from_stage ("design" or "setup")',
                 'from_stage ("design", "setup", or "solve" to solve the same design and faces again)')
    p = _replace(p, "- A launch_variant is legal only when a GPU slot is free", "except when the operator asks for one. ", "- ")
    p = _replace(p, "- Prefer a fix to a fresh variant.", "(the code refuses more).",
                 '- "fix_candidates" in the state lists solved designs that miss a limit by a little: what each misses '
                 "and what it has to spare.")
    return p.replace(" A repeated script or a repeated face choice is stopped by code.", "")


# ---------------- parsing ----------------
def _load_obj(text):
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    obj = json.loads(t[t.index("{"):t.rindex("}") + 1])
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    return obj


def parse_reply(text):
    """(raw actions, None) or (None, error). The actions are still plain dictionaries: validate_actions checks
    each one on its own, so one bad action does not cost the others."""
    try:
        obj = _load_obj(text)
    except ValueError:
        return None, "the reply is not a JSON object"
    raw = obj.get("actions")
    if not isinstance(raw, list):
        return None, "the reply has no actions list"
    if len(raw) > MAX_ACTIONS:
        return None, f"{len(raw)} actions, at most {MAX_ACTIONS}"
    return raw, None


def reply_message(text):
    """The model's short answer to the operator, or None."""
    try:
        m = _load_obj(text).get("message")
    except ValueError:
        return None
    return m.strip()[:MAX_MESSAGE] if isinstance(m, str) and m.strip() else None


def parse_start(text, bounds):
    """(defaults {stage: settings dict}, note). A stage whose settings do not validate is left out of the defaults
    and named in the note; unparsable text gives ({}, error)."""
    try:
        obj = _load_obj(text)
    except ValueError:
        return {}, "the reply is not a JSON object"
    d = obj.get("defaults")
    if not isinstance(d, dict):
        return {}, "the reply has no defaults object"
    out, notes = {}, []
    for stage in ("design", "setup", "solve"):
        if not d.get(stage):
            continue
        try:
            s = SettingsIn.model_validate(d[stage]).model_dump(exclude_none=True)
        except ValidationError as e:
            notes.append(f"{stage}: {_one_line(e)}")
            continue
        bad = check_settings(s, bounds)
        if bad:
            notes.append(f"{stage}: " + "; ".join(bad))
            continue
        if s:
            out[stage] = s
    return out, ("; ".join(notes) or None)


def _one_line(e):
    return " ".join(str(e).split())[:200]


# ---------------- validation ----------------
def check_settings(s, bounds):
    """Reasons a settings dict is not allowed; empty when it is."""
    out = []
    for k, v in s.items():
        if k == "fidelity":
            if v not in FIDELITY_RANK:
                out.append(f"fidelity {v!r} is not coarse, medium or fine")
            continue
        if k not in bounds:
            out.append(f"{k} cannot be set by the controller")
            continue
        lo, hi = bounds[k]
        if k in INT_SETTINGS and (isinstance(v, bool) or not isinstance(v, int)):
            out.append(f"{k} must be an integer")
        elif not lo <= v <= hi:
            out.append(f"{k}={v} is outside {lo} to {hi}")
    return out


def _reasons(a, view, variants_so_far=0):
    """Why action `a` (a dict with action, design_id, parent_id, mode, from_stage) is not legal now. Empty: legal."""
    caps, designs, kind = view["caps"], view["designs"], a["action"]
    if view.get("ended"):
        return ["the campaign has ended"]
    out = []
    if kind == "stop":
        return [] if view["kind"] == "user" else ["stop is only allowed when the operator typed a message"]
    if kind == "launch_variant":
        mode, pid = a.get("mode"), a.get("parent_id")
        if mode not in ("fresh", "from_parent"):
            return ["launch_variant needs mode fresh or from_parent"]
        if view["n_designs"] + variants_so_far >= caps["max_designs"]:
            out.append(f"max_designs {caps['max_designs']} reached")
        if not view["budget_left"]:
            out.append("the compute budget cannot afford another launch")
        if view["kind"] != "user" and not view.get("gpu_free", True) and not view.get("free"):
            out.append("no GPU slot is free: a new design would only wait in the queue")
        parent = designs.get(pid) if pid else None
        if mode == "from_parent":
            if parent is None:
                out.append(f"parent {pid!r} does not exist")
            elif not parent["solved"] or parent["discarded"]:
                out.append(f"parent {pid!r} is not a solved design that was kept")
            elif parent.get("fixes", 0) >= caps.get("fix_cap", 2) and not view.get("free"):
                out.append(f"parent {pid!r} already has {caps.get('fix_cap', 2)} fixes: try another design")
        elif pid is not None and parent is None:
            out.append(f"design {pid!r} does not exist")
        return out
    did = a.get("design_id")
    d = designs.get(did) if did else None
    if d is None:
        return [f"design {did!r} does not exist"]
    trig = view["trigger"] == did
    if kind == "keep":
        if not (trig and view["kind"] == "solve"):
            out.append("keep applies only to the design whose solve is being decided")
    elif kind == "rerun":
        stage = a.get("from_stage")
        if not (trig and view["kind"] == "failure"):
            out.append("rerun applies only to the design whose failure is being decided")
        if stage not in (("design", "setup", "solve") if view.get("free") else ("design", "setup")):
            out.append("rerun needs from_stage design or setup")
        elif stage == "solve" and not d["has_choice"]:
            out.append("there is no face choice to solve again")
        elif stage == "setup" and not d["has_design"]:
            out.append("there is no valid design to set up again")
        if d["reruns"] >= caps["rerun_cap"] and not view.get("free"):
            out.append(f"rerun cap of {caps['rerun_cap']} reached")
        if d["local_tokens"] > caps["design_token_cap"] and not view.get("free"):
            out.append(f"design used {d['local_tokens']} local tokens, cap {caps['design_token_cap']}")
        if not view["budget_left"]:
            out.append("the compute budget cannot afford another launch")
    elif kind == "refine":
        if not d["solved"] or d["discarded"]:
            out.append("refine needs a solved design that was not discarded")
        elif not d["has_choice"]:
            out.append("the design has no saved face choice")
        if d["inflight"]:
            out.append(f"a {d['inflight']} launch of this design is still running")
        if d["deciding"] and not trig:
            out.append("another decision is open on this design")
        if d["refines"] >= caps["refine_cap"] and not view.get("free"):
            out.append(f"refine cap of {caps['refine_cap']} reached")
        if not view["budget_left"]:
            out.append("the compute budget cannot afford another launch")
    elif kind == "cancel":
        if d["discarded"]:
            out.append("the design is already discarded")
        elif d["terminal"] and not d["solved"]:
            out.append("the design has already finished without a solve")
        if d["deciding"] and not trig:
            out.append("another decision is open on this design")
    return out


def variant_id(taken, first_id, source_id):
    """The id of a new design. taken: the ids so far. source_id: the design whose instructions or script it is
    made from. The new one is named after it (from x, x_v1 or x_v2: x_vN, N the lowest number not in use).
    source_id None: new instructions from the planner, so it gets an 8-character id of its own, like the first
    designs: made from first_id and a count, so that it is the same from run to run."""
    if not source_id:
        k = 1
        while (new := hashlib.sha1(f"{first_id}:{k}".encode()).hexdigest()[:8]) in taken:
            k += 1
        return new
    stem = re.sub(r"(_v\d+)+$", "", source_id)
    k = 1
    while f"{stem}_v{k}" in taken:
        k += 1
    return f"{stem}_v{k}"


def _missing_parent(d, view, taken):
    """The parent meant by a from_parent action that has no parent_id: its design_id, else the first design named
    in its why or advice, else the closest fix candidate (view["fix_candidates"], ids) that this reply has not
    used. Only designs that can be a parent count. None when there is no such design."""
    cap = float("inf") if view.get("free") else view["caps"].get("fix_cap", 2)
    able = [p for p, v in view["designs"].items() if v["solved"] and not v["discarded"] and v.get("fixes", 0) < cap]
    if d.get("design_id") in able:
        return d["design_id"]
    text = f"{d.get('why', '')}\n{d.get('advice', '')}"
    named = [(m.start(), p) for p in able for m in [re.search(rf"(?<!\w){re.escape(p)}(?!\w)", text)] if m]
    if named:
        return min(named)[1]
    return next((p for p in view.get("fix_candidates") or [] if p in able and p not in taken), None)


def validate_actions(raw, view):
    """(valid, rejected). valid: normalized action dicts (None fields removed), in order. rejected: {index,
    action, reasons}. Each action is checked on its own; a design gets at most one action per reply. A from_parent
    launch without parent_id gets one from _missing_parent before it is checked."""
    valid, rejected, seen, variants, taken = [], [], set(), 0, set()
    for i, item in enumerate(raw):
        try:
            a = ActionIn.model_validate(item)
        except ValidationError as e:
            rejected.append({"index": i, "action": str(item)[:200], "reasons": [_one_line(e)]})
            continue
        d = a.model_dump(exclude_none=True)
        if d["action"] == "launch_variant" and d.get("mode") == "from_parent" and not d.get("parent_id"):
            pid = _missing_parent(d, view, taken)
            if pid:
                d["parent_id"] = pid
        reasons = []
        if len(a.advice or "") > MAX_ADVICE:
            reasons.append(f"advice is {len(a.advice)} characters, at most {MAX_ADVICE}")
        if len(a.why) > MAX_WHY:
            reasons.append(f"why is {len(a.why)} characters, at most {MAX_WHY}")
        reasons += check_settings(d.get("settings") or {}, view["bounds"])
        key = d.get("design_id") if d["action"] != "launch_variant" else None
        if key is not None and key in seen:
            reasons.append("a second action on the same design in one reply")
        reasons += _reasons(d, view, variants)
        if reasons:
            rejected.append({"index": i, "action": d, "reasons": reasons})
            continue
        if key is not None:
            seen.add(key)
        if d["action"] == "launch_variant":
            variants += 1
            if d.get("parent_id"):
                taken.add(d["parent_id"])
        valid.append(d)
    return valid, rejected


def legal_actions(view):
    """What code would accept now, for the snapshot: per design the legal actions, and the variant modes."""
    out = {}
    for did in view["designs"]:
        kinds = []
        for kind in ("keep", "refine", "cancel"):
            if not _reasons({"action": kind, "design_id": did}, view):
                kinds.append(kind)
        for stage in ("design", "setup", "solve"):
            if not _reasons({"action": "rerun", "design_id": did, "from_stage": stage}, view):
                kinds.append(f"rerun(from_stage={stage})")
        if kinds:
            out[did] = kinds
    variants = []
    if not _reasons({"action": "launch_variant", "mode": "fresh"}, view):
        variants.append("fresh")
    parents = [d for d in view["designs"]
               if not _reasons({"action": "launch_variant", "mode": "from_parent", "parent_id": d}, view)]
    if parents:
        variants.append({"from_parent": parents})
    legal = {"designs": out, "launch_variant": variants}
    if not _reasons({"action": "stop"}, view):
        legal["stop"] = True
    return legal


# ---------------- scoring ----------------
def design_from_row(row):
    return S.design_from_record({"design_id": row["design_id"], "status": row["status"],
                                 "metrics": row.get("metrics") or {}, "fidelity": row.get("fidelity")})


def rank_rows(rows, limits, objectives, tbounds=None):
    """Step 8 scoring of every design that has a solve result and was not discarded."""
    designs = [design_from_row(r) for r in rows if r.get("status") == "success" and not r.get("discarded")]
    return S.score_designs(designs, objectives, limits, tbounds or None)


def goal_count(rows, limits, objectives, tbounds=None):
    """How many designs meet every limit."""
    return sum(1 for e in rank_rows(rows, limits, objectives, tbounds).entries if e.feasible)


def is_flagged(rows, design_id, limits, objectives, tbounds=None):
    """A solve worth the LLM's attention: it misses a limit, has warnings, is unscored, or is on the best front."""
    ranking = rank_rows(rows, limits, objectives, tbounds)
    try:
        e = ranking.get(design_id)
    except KeyError:
        return True
    row = next((r for r in rows if r["design_id"] == design_id), {})
    return (not e.scored) or (not e.feasible) or e.front == 0 or row.get("warnings", 0) > 0


def limit_report(metrics, limits, fidelity=None):
    """check_limits(...).as_dict() for one set of ResultRecord metrics, with the fidelity added."""
    d = design_from_row({"design_id": "x", "status": "success", "metrics": metrics, "fidelity": fidelity})
    rep = S.check_limits(d, limits).as_dict()
    rep["fidelity"] = fidelity
    return rep


# ---------------- what the model reads ----------------
def _round(x, nd=4):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
    return x


def fix_candidates(rows, limits, ranking, legal, n=3):
    """Solved designs that miss the limits by a little and can be a from_parent parent now, closest first: what each
    one misses (over_by, over_pct) and what it has to spare (spare, spare_pct). Computed by code from the solve
    metrics, so the model does not have to find the near misses in the score list."""
    parents = set()
    for v in (legal or {}).get("launch_variant", []):
        if isinstance(v, dict):
            parents.update(v.get("from_parent", []))
    out = []
    for e in ranking.entries:
        if not e.scored or e.feasible or e.violation is None or e.violation > FIX_MAX_VIOLATION or e.design_id not in parents:
            continue
        row = next((r for r in rows if r["design_id"] == e.design_id), None)
        if row is None:
            continue
        over, spare = {}, {}
        for c in limit_report(row.get("metrics") or {}, limits, e.fidelity)["limits"]:
            if c["value"] is None:
                continue
            scale = abs(c["limit"]) or 1.0
            if c["ok"]:
                gap = (c["limit"] - c["value"]) if c["kind"] == "max" else (c["value"] - c["limit"])
                spare[c["metric"]] = {"value": c["value"], "limit": c["limit"], "spare": gap,
                                      "spare_pct": 100 * gap / scale}
            else:
                over[c["metric"]] = {"value": c["value"], "limit": c["limit"], "over_by": c["excess"],
                                     "over_pct": 100 * c["excess"] / scale}
        out.append({"design": e.design_id, "fidelity": e.fidelity, "violation": e.violation, "misses": over,
                    "spare": spare})
    out.sort(key=lambda x: x["violation"])
    return [{**x, "misses": _round(x["misses"], 2), "spare": _round(x["spare"], 2)} for x in out[:n]]


def build_snapshot(*, kind, focus, rows, limits, objectives, tbounds, goal_k, budget, resources, legal, bounds, brief,
                   user=None):
    """The state at a decision point, as a plain dictionary (compact JSON is about 2,000 to 3,500 tokens).
    kind: "failure", "solve", "idle" or "user". user: the operator's messages so far, oldest first. focus: what the trigger is about (see StageController._focus)."""
    ranking = rank_rows(rows, limits, objectives, tbounds)
    shown = [lim.metric for lim in limits]
    metrics = {r["design_id"]: design_from_row(r).metrics for r in rows}
    scores = []
    for e in ranking.entries:
        if not e.scored:
            continue
        line = {"design": e.design_id, "fidelity": e.fidelity}
        line.update({m: metrics[e.design_id].get(m) for m in shown})
        line.update(feasible=e.feasible, violation=e.violation, front=e.front, tchebycheff=e.tchebycheff, rank=e.rank)
        scores.append(line)
    designs = [{"design": r["design_id"], "state": r["state"], "fidelity": r.get("fidelity"),
                "parent": r.get("parent"), "discarded": r.get("discarded", False),
                **({"failed_resolve": r["failed_resolve"]} if r.get("failed_resolve") else {})} for r in rows]
    feasible_now = sum(1 for e in ranking.entries if e.feasible)
    snap = {"decision_point": kind, "brief": brief,
            "goal": {"feasible_designs_needed": goal_k, "feasible_now": feasible_now},
            "budget": budget, "resources": resources, "focus": focus, "designs": designs, "scores": scores,
            "ideal_used": ranking.ideal, "nadir_used": ranking.nadir, "legal": legal, "setting_bounds": bounds}
    fixes = fix_candidates(rows, limits, ranking, legal)
    if fixes:
        snap["fix_candidates"] = fixes
    if user:
        snap["operator_messages"] = user
    return snap


def build_start_snapshot(*, brief, limits, budget, resources, defaults, bounds, n_designs, goal_k):
    return {"decision_point": "start", "brief": brief, "goal": {"feasible_designs_needed": goal_k},
            "limits": [{"metric": l.metric, "kind": l.kind, "value": l.value} for l in limits],
            "designs_to_launch": n_designs, "budget": budget, "resources": resources,
            "table_defaults": defaults, "setting_bounds": bounds,
            "reply": "Return {\"defaults\": {\"design\": {...}, \"setup\": {...}, \"solve\": {...}}, \"why\": \"...\"}. "
                     "Include only the settings you want to change from table_defaults."}


def snapshot_text(kind, snap):
    return f"Decision point: {kind}\n" + json.dumps(_round(snap), separators=(",", ":"), default=str)


# ---------------- hints ----------------
def compose_hint(base, advice):
    """The code-built hint plus the model's short note. None when both are empty."""
    note = f"Controller note: {advice.strip()}" if advice and advice.strip() else None
    return "\n\n".join(x for x in (base, note) if x) or None


def limit_lines(report):
    lines = []
    for c in report["limits"]:
        unit = UNITS.get(c["metric"], "")
        if c["value"] is None:
            lines.append(f"- {c['metric']}: no value")
            continue
        sense = "at most" if c["kind"] == "max" else "at least"
        verdict = "met" if c["ok"] else f"not met, off by {c['excess']:.4g}"
        lines.append(f"- {c['metric']} {c['value']:.4g} {unit}; limit {sense} {c['limit']:g}: {verdict}".replace(" ;", ";"))
    return lines


def variant_hint(mode, script, report, advice):
    """The hint of a launch_variant design. fresh: only the advice (no parent script). from_parent: the parent's
    script, its limits report and what to do."""
    if mode == "fresh":
        return compose_hint(None, advice)
    base = "\n".join([
        "Here is an existing design. It can be simulated but does not yet meet every requirement:",
        "```python", script, "```",
        f"Its simulation results against the limits ({report.get('fidelity') or 'coarse'} mesh):",
        *limit_lines(report),
        "Change the geometry to fix what is missing and keep what already passes. Return the complete corrected "
        "script in a single python code block, following the original rules."])
    return compose_hint(base, advice)


def launch_signature(design_id, stage, settings, hint):
    """Two launches with the same signature would repeat each other."""
    return json.dumps([design_id, stage, settings, hint], sort_keys=True, default=str)
