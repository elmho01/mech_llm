"""The parts of the LLM controller that need no AuCaM.

campaign_controller.StageController (modes with cloud_controller true) calls these; nothing here imports AuCaM, reads a
stage record or calls a model: every function works on plain dictionaries.

  limits_from_job, brief_from_job     the limits and the brief the controller reads, from job.requirements
  rank_rows, goal_count, is_flagged   scoring (scoring.py) over one row per design (best-fidelity result)
  build_snapshot, snapshot_text       what the model reads at a decision point
  ReplyIn, StartIn                    the shape of the model's answer (what it is told: prompts/controller.md)
  parse_reply, parse_start            the answer, as plain dictionaries, or an error text
  validate_actions, legal_actions     which actions code will accept now (a pure function of `view`)
  compose_hint, variant_hint          the hint texts: facts from code, the model adds only a short note

A "row" is one design: {design_id, state, status ("success" when it has a solve result), fidelity, metrics (the
ResultRecord metrics, field names as in schemas.Metrics), discarded, warnings (a count), parent}.

A "view" is the state validation needs: {kind ("failure", "solve", "idle"), trigger (design_id or None), ended,
n_designs, budget_left, gpu_free, caps_apply and rerun_from_solve (the mode's caps and rerun_from_solve),
end_round (may the model end the round now),
caps {rerun_cap, refine_cap, fix_cap, max_designs}, bounds, designs {design_id: {state, solved,
discarded, terminal, deciding, inflight, has_design, has_choice, reruns, refines, local_tokens, fixes}}}.
"""
from __future__ import annotations

import hashlib
import dataclasses
import json
import pathlib
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, ValidationError

from core import checks
from controller import controller_prompts as P
from core import prompt_files
from core import scoring as S

CONFIG_PATH = pathlib.Path(__file__).parent.parent / "settings" / "scoring_config.json"
_CHECKS = checks.load("controller")
MAX_ACTIONS = _CHECKS["max_actions"]
MAX_ADVICE = _CHECKS["max_advice_chars"]
MAX_WHY = _CHECKS["max_why_chars"]
MAX_MESSAGE = _CHECKS["max_message_chars"]                   # the model's reply to an operator message
FIX_MAX_VIOLATION = _CHECKS["fix_max_violation"]            # a solved design that misses by up to this much (summed, as a fraction of the
                                    # limits) is shown as a fix candidate; 0.30 is a starting value, not tuned
FIDELITY_RANK = {"coarse": 0, "medium": 1, "fine": 2}
NEAR_METRICS = ("displacement", "safety_factor")     # the limits refine_near_limit (settings/modes.csv) watches
REFINE_MARGIN = 0.10                                  # when the value table has no rules.refine_margin
INT_SETTINGS = ("design_attempts", "setup_attempts", "seed", "timeout_s", "solver_threads", "cad_review_rounds",
                "node_budget")
UNITS = {"mass": "g", "displacement": "mm", "stiffness": "N/mm", "safety_factor": ""}

# Starting values, not tuned. value_table.json "bounds" and "controller" and "goal" override them key by key.
DEFAULT_BOUNDS = {
    "design_attempts": [1, 2], "design_temperature": [0.0, 1.0],
    "setup_attempts": [1, 2], "setup_temperature": [0.0, 1.0],
    "seed": [0, 2147483647], "timeout_s": [60, 600], "solver_threads": [1, 16],
    "cad_review_rounds": [0, 3],     # offered to the model only when the mode says cad_review llm
}
DEFAULT_CONTROLLER = {
    "decide_timeout_s": 45, "max_decisions": 300, "max_designs": 50,
    "plan_timeout_s": 90, "plan_failure_cap": 3,       # the planner call for a fresh variant
    "refine_cap": 2, "fix_cap": 2, "idle_cooldown_s": 60,
}
# gone from the value table: a table that still has them is refused (who decides what is in settings/modes.csv)
MOVED_TO_MODES = {"llm_control": "gone: --mode llm always has full control, --mode mixed is the capped one",
                  "mixed_routine": "gone: settings/modes.csv row routine_failures_to_rules"}
DEFAULT_GOAL = {"feasible_designs": 3}
DEFAULT_ROUNDS = {"max_rounds": 3, "design_failure_limit": 4, "cloud_reserve_usd": 0.005, "stop_grace_s": 60,
                  "round_check_every": 0}


def clean(block):
    """A value-table block without its _note style keys."""
    return {k: v for k, v in (block or {}).items() if not str(k).startswith("_")}


# ---------------- the brief and the limits ----------------
def limits_from_job(job):
    """The limits the controller scores against. They come from the job's requirements, so a hint cannot change them."""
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


# scoring metric -> the request's priority that weighs it; a metric not listed gets weight 0
PRIORITY_OF = {"mass": "mass", "displacement": "stiffness", "stiffness": "stiffness"}


def priority_objectives(priorities, path=CONFIG_PATH):
    """objectives_from_config with each weight taken from the request's priorities ({"mass": .., "stiffness": ..}).
    The weights only order designs inside a Pareto front; the fronts and the limits do not change."""
    objectives, tbounds = objectives_from_config(path)
    weighted = [dataclasses.replace(o, weight=float(priorities.get(PRIORITY_OF.get(o.metric), 0.0)))
                for o in objectives]
    return (weighted if any(o.weight for o in weighted) else objectives), tbounds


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
    cad_review_rounds: Optional[int] = None


class ActionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["keep", "rerun", "refine", "launch_variant", "cancel", "stop", "end_round"]
    design_id: Optional[str] = None       # keep, rerun, refine, cancel
    # mode must stay ahead of parent_id: the model fills the reply in this order, writes the mode first and, with
    # parent_id listed before it, never added the parent (every fix in the first real runs was rejected)
    mode: Optional[Literal["fresh", "from_parent"]] = None      # launch_variant
    parent_id: Optional[str] = None       # launch_variant: the design to fix (from_parent) or to copy the brief of (fresh)
    from_stage: Optional[Literal["design", "setup", "solve"]] = None     # rerun ("solve": rerun_from_solve only)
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
    """The answer at the start of a campaign (first_launch_settings llm): first-launch settings per stage."""
    model_config = ConfigDict(extra="forbid")
    defaults: DefaultsIn
    why: str = ""


# setup_prepares (settings/modes.csv): the settings also hold the mesh numbers. Separate forms, so that the other
# modes are sent the same response schema as before. ActionInPrepared only checks actions: the reply that holds them
# is sent with no schema (campaign_controller._reply_form)
class SettingsInPrepared(SettingsIn):
    elements_across: Optional[float] = None
    node_budget: Optional[int] = None
    size_floor_mm: Optional[float] = None


class ActionInPrepared(ActionIn):
    settings: Optional[SettingsInPrepared] = None


class DefaultsInPrepared(DefaultsIn):
    design: Optional[SettingsInPrepared] = None
    setup: Optional[SettingsInPrepared] = None
    solve: Optional[SettingsInPrepared] = None


class StartInPrepared(StartIn):
    defaults: DefaultsInPrepared


def _without_null(node):
    """A JSON schema with each "X or null" written as X."""
    if isinstance(node, list):
        return [_without_null(x) for x in node]
    if not isinstance(node, dict):
        return node
    options = node.get("anyOf")
    if options and len(options) == 2 and {"type": "null"} in options:
        rest = {k: v for k, v in node.items() if k not in ("anyOf", "default")}
        node = {**rest, **next(x for x in options if x != {"type": "null"})}
    return {k: _without_null(v) for k, v in node.items()}


def prepared_schema(form):
    """The response schema of a prepared form. An optional field may only be left out, not also be null: the API
    limits how many "or null" fields a schema has and refused the form (400 Schema is too complex). fidelity, which
    these modes do not have, is left out."""
    schema = form.model_json_schema()
    schema["$defs"]["SettingsInPrepared"]["properties"].pop("fidelity")
    return _without_null(schema)


# ---------------- launch_scheduler llm: the model starts the launches ----------------
class ScheduleIn(BaseModel):
    """Which waiting launches start now."""
    model_config = ConfigDict(extra="forbid")
    start: list[str]
    why: str = ""


# ---------------- parsing ----------------
def _load_obj(text):
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    obj = json.loads(t[t.index("{"):t.rindex("}") + 1])
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    return obj


class RoundCheckIn(BaseModel):
    """The answer to the round check (rounds.round_check_every): end this round now, or go on."""
    model_config = ConfigDict(extra="forbid")
    end_round: bool
    why: str = ""


def parse_round_check(text):
    """((end_round, why), None) or (None, error)."""
    try:
        obj = _load_obj(text)
    except ValueError:
        return None, "the reply is not a JSON object"
    end = obj.get("end_round")
    if not isinstance(end, bool):
        return None, "the reply does not say end_round true or false"
    why = obj.get("why")
    return (end, why.strip()[:MAX_WHY] if isinstance(why, str) else ""), None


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


def parse_start(text, bounds, prepared=False):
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
            s = (SettingsInPrepared if prepared else SettingsIn).model_validate(d[stage]).model_dump(exclude_none=True)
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
    capped = view.get("caps_apply", True)            # the mode's caps: false lifts every cap check below
    if view.get("ended"):
        return ["the campaign has ended"]
    out = []
    if kind == "stop":
        return [] if view["kind"] == "user" else ["stop is only allowed when the operator typed a message"]
    if kind == "end_round":
        return [] if view.get("end_round") else ["end_round is not available now"]
    if kind == "launch_variant":
        mode, pid = a.get("mode"), a.get("parent_id")
        if mode not in ("fresh", "from_parent"):
            return ["launch_variant needs mode fresh or from_parent"]
        if view["n_designs"] + variants_so_far >= caps["max_designs"]:
            out.append(f"max_designs {caps['max_designs']} reached")
        if not view["budget_left"]:
            out.append("the compute budget cannot afford another launch")
        if view["kind"] != "user" and not view.get("gpu_free", True) and capped:
            out.append("no GPU slot is free: a new design would only wait in the queue")
        parent = designs.get(pid) if pid else None
        if mode == "from_parent":
            if parent is None:
                out.append(f"parent {pid!r} does not exist")
            elif not parent["solved"] or parent["discarded"]:
                out.append(f"parent {pid!r} is not a solved design that was kept")
            elif parent.get("fixes", 0) >= caps.get("fix_cap", 2) and capped:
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
        if stage not in (("design", "setup", "solve") if view.get("rerun_from_solve") else ("design", "setup")):
            out.append("rerun needs from_stage design or setup")
        elif stage == "solve" and not d["has_choice"]:
            out.append("there is no face choice to solve again")
        elif stage == "setup" and not d["has_design"]:
            out.append("there is no valid design to set up again")
        if d["reruns"] >= caps["rerun_cap"] and capped:
            out.append(f"rerun cap of {caps['rerun_cap']} reached")
        if not view["budget_left"]:
            out.append("the compute budget cannot afford another launch")
    elif kind == "refine":
        if not d["solved"] or d["discarded"]:
            out.append("refine needs a solved design that was not discarded")
        elif not d.get("worth_refining", True):
            out.append("refine only when deflection or safety factor is within the refine margin of its limit and no "
                       "other limit is missed")
        elif not d["has_choice"]:
            out.append("the design has no saved face choice")
        if d["inflight"]:
            out.append(f"a {d['inflight']} launch of this design is still running")
        if d["deciding"] and not trig:
            out.append("another decision is open on this design")
        if d["refines"] >= caps["refine_cap"] and capped:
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
    cap = view["caps"].get("fix_cap", 2) if view.get("caps_apply", True) else float("inf")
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
            a = (ActionInPrepared if view.get("prepared") else ActionIn).model_validate(item)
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
    if not _reasons({"action": "end_round"}, view):
        legal["end_round"] = True
    return legal


# ---------------- scoring ----------------
def design_from_row(row):
    return S.design_from_record({"design_id": row["design_id"], "status": row["status"],
                                 "metrics": row.get("metrics") or {}, "fidelity": row.get("fidelity")})


def rank_rows(rows, limits, objectives, tbounds=None):
    """Score every design that has a solve result and was not discarded."""
    designs = [design_from_row(r) for r in rows if r.get("status") == "success" and not r.get("discarded")]
    return S.score_designs(designs, objectives, limits, tbounds or None)


def goal_count(rows, limits, objectives, tbounds=None):
    """How many designs meet every limit. A result still waiting for a finer solve (row "near_limit") does not
    count."""
    near = {r["design_id"] for r in rows if r.get("near_limit")}
    return sum(1 for e in rank_rows(rows, limits, objectives, tbounds).entries
               if e.feasible and e.design_id not in near)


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


def next_fidelity(fidelity):
    """The level one finer than `fidelity`, or None at the finest."""
    rank = FIDELITY_RANK.get(fidelity)
    return None if rank is None else next((f for f, r in FIDELITY_RANK.items() if r == rank + 1), None)


def near_in(report, margin):
    """The limits of a limit_report that a finer solve could settle: the watched ones whose value is within `margin`
    (a fraction of the limit) of the limit, passing or failing. Empty when some limit fails that a finer solve could
    not mend (mass, or a watched one further out than the margin): the design fails anyway."""
    def close(c):
        return (c["metric"] in NEAR_METRICS and c["value"] is not None
                and abs(c["value"] - c["limit"]) <= margin * abs(c["limit"]))
    if any(not c["ok"] and not close(c) for c in report["limits"]):
        return ()
    return tuple(c["metric"] for c in report["limits"] if close(c))


def near_limits(metrics, limits, margin):
    """near_in for one set of ResultRecord metrics."""
    return near_in(limit_report(metrics, limits), margin)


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
                   user=None, round_info=None):
    """The state at a decision point, as a plain dictionary (compact JSON is about 2,000 to 3,500 tokens).
    kind: "failure", "solve", "idle", "user" or "round". user: the operator's messages so far, oldest first. focus: what the trigger is about (see StageController._focus)."""
    ranking = rank_rows(rows, limits, objectives, tbounds)
    shown = [lim.metric for lim in limits]
    metrics = {r["design_id"]: design_from_row(r).metrics for r in rows}
    scores = []
    for e in ranking.entries:
        if not e.scored:
            continue
        row = next(r for r in rows if r["design_id"] == e.design_id)
        line = {"design": e.design_id, **({"nodes": row["nodes"]} if "nodes" in row else {"fidelity": e.fidelity})}
        line.update({m: metrics[e.design_id].get(m) for m in shown})
        line.update(feasible=e.feasible, violation=e.violation, score=_round(e.score, 4), front=e.front, rank=e.rank)
        scores.append(line)
    designs = [{"design": r["design_id"], "state": r["state"],
                **({"nodes": r["nodes"]} if "nodes" in r else {"fidelity": r.get("fidelity")}),
                "parent": r.get("parent"), "discarded": r.get("discarded", False),
                **({"failed_resolve": r["failed_resolve"]} if r.get("failed_resolve") else {}),
                **({"needs_finer_solve": {"limits": r["near_limit"], **(
                        {"nodes_at_least": r["nodes_to_confirm"]} if "nodes" in r else
                        {"fidelity": next_fidelity(r["fidelity"])})}}
                   if r.get("near_limit") and not r.get("no_more_re_solves")
                   and not r["state"].startswith("running") else {})} for r in rows]
    feasible_now = goal_count(rows, limits, objectives, tbounds)
    snap = {"decision_point": kind, "brief": brief,
            "goal": {"feasible_designs_needed": goal_k, "feasible_now": feasible_now},
            "budget": budget, "resources": resources, "focus": focus, "designs": designs, "scores": scores,
            "legal": legal, "setting_bounds": bounds}
    fixes = fix_candidates(rows, limits, ranking, legal)
    if fixes:
        snap["fix_candidates"] = fixes
    if user:
        snap["operator_messages"] = user
    if round_info:
        snap["round"] = round_info
    return snap


def build_start_snapshot(*, brief, limits, budget, resources, defaults, bounds, n_designs, goal_k, round_info=None):
    """round_info: given only when there is something to tell at the start (the round before's feedback)."""
    return {**({"round": round_info} if round_info else {}),
            "decision_point": "start", "brief": brief, "goal": {"feasible_designs_needed": goal_k},
            "limits": [{"metric": l.metric, "kind": l.kind, "value": l.value} for l in limits],
            "designs_to_launch": n_designs, "budget": budget, "resources": resources,
            "table_defaults": defaults, "setting_bounds": bounds,
            "reply": P.START_REPLY_HINT}


def snapshot_text(kind, snap):
    return f"Decision point: {kind}\n" + json.dumps(_round(snap), separators=(",", ":"), default=str)


# ---------------- hints ----------------
def compose_hint(base, advice):
    """The code-built hint plus the model's short note. None when both are empty."""
    note = prompt_files.fill(P.CONTROLLER_NOTE, advice=advice.strip()) if advice and advice.strip() else None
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
        P.VARIANT_PARENT_INTRO,
        "```python", script, "```",
        prompt_files.fill(P.VARIANT_RESULTS, fidelity=report.get("fidelity") or "coarse"),
        *limit_lines(report),
        P.VARIANT_TASK])
    return compose_hint(base, advice)


def launch_signature(design_id, stage, settings, hint):
    """Two launches with the same signature would repeat each other."""
    return json.dumps([design_id, stage, settings, hint], sort_keys=True, default=str)
