"""Steps 7 and 9: an AuCaM execution campaign made of `design`, `setup` and `solve` stage workflows.

    run = run_campaign_sync(jobs, mode="rules")        # jobs: list of schemas.JobSpec
    run.results["ab12cd34"]                             # a schemas.ResultRecord, same shape as pipeline.run_job's
    run.stages["ab12cd34"]                              # the StageRecords of that design, oldest first
    run.decisions                                       # the controller's log: stage record in, action out

Flow. The controller launches one `design` workflow per job. Each stage workflow runs one attempt on a worker
thread (stages.design_stage / setup_stage / solve_stage) and reports a small summary plus the path of its stage
record. On completion the controller reads the stage record and chooses the next launch:

  design success  -> `setup` (HIGH priority, so finished designs move on first)
  setup success   -> `solve` (HIGH priority), unless the agent chose faces that already failed on this design
  solve success   -> the design is done (static, rules); a decision point (llm, mixed)
  any failure     -> static mode: the design ends with that failure.
                     rules mode: rerun with a hint, or stop (see rules_action).
                     llm, mixed: see below.

Setup and solve are separate workflows so that the controller sees the face choice before any solve and can act
on a failed solve without repeating the setup model call.

`run_job` (pipeline.py) is not used: it stays outside as the whole-job baseline.

Controller modes
  static   launch only: fixed settings, no rerun, no cancel.
  rules    the same, plus reruns with a hint inside a rerun cap, and stops on repeated failure.
  llm      step 9. A cloud model (role "controller") decides at every failure, every solve and whenever a local-model
           slot is free, and once at the start for the first-launch settings. Code builds the snapshot it reads,
           validates each action it returns (controller_llm.validate_actions) and applies the valid ones.
  mixed    step 9. Rules decide the first failure of a routine class (value table controller.mixed_routine) and
           keep a solve that is not flagged; the model decides the rest; rules answer when it cannot.
  static and rules behave exactly as in step 7 (the baselines stay valid).

Actions of the model: keep, rerun, refine (solve again with other settings, no model call), launch_variant
(fresh: a new try at the same brief; from_parent: a fix of a solved design), cancel (discard). The model may stop the
campaign only when the operator typed a message that asks for it; otherwise in llm and mixed it ends only when
`goal.feasible_designs` designs meet every limit (requirements_met) or compute runs out, which is why both modes
need a `spending` budget; the key "usd" in it caps the cloud spend of the controller itself. A design that is still unfinished when compute
runs out returns its best solve if it has one. If every design has finished, the goal is not met, budget remains
and the model offers nothing, the campaign ends with end_reason "no_further_work".

Operator messages: with run_campaign(user_input=True) every line typed in the terminal goes to the model at once
(decision point "user"). It may answer in "message" and act, including stop (no new launches, running stages
finish, every design returns its best result). The messages stay in every later snapshot.

The model call runs on a worker thread; decide() collects the answer on a later poll, so the campaign never waits
on the network. A call that is late, fails, is refused or is not valid JSON is dropped and replaced by a fallback:
mixed takes the rules' action for a failure and keeps a solve; llm leaves the run unchanged (a failed design ends
with its failure, a solved design is kept, an idle decision does nothing). Fallbacks are counted. All controller
state is touched only on the event-loop thread.

Every decision is logged with the snapshot it was made from, to <workdir>/decisions.jsonl; for a model call the
full snapshot and reply are in <workdir>/controller/NNN_<kind>.json.

Fresh variants (step 10): with run_campaign(variant_planner=...) a "fresh" launch_variant without a parent_id first
asks the planner for a
new design (intent, CAD prompt, setup prompt) on a worker thread; the requirements stay the campaign's. The design
is queued when the answer arrives. A late, failed or invalid answer adds no variant, and after plan_failure_cap such
answers in a row fresh variants are refused. Without a variant_planner a fresh variant copies the first job, as before.

Cancel is between stages only, as in run_job: CancelBoard.cancel(design_id) or CancelBoard.stop() makes the next
stage of that design return a cancelled record before it starts any work. A stage already running is not
interrupted (a thread, a subprocess or a model call cannot be stopped from asyncio).

Everything the controller chooses per launch comes from value_table.json (or the dict you pass as `table`).
"""
import asyncio, concurrent.futures, contextlib, copy, json, os, pathlib, queue, sys, threading, time, uuid
from dataclasses import dataclass, field

import controller_llm as C
import ledger
import llm
from aucam import (CampaignBudget, CampaignController, CampaignManager, CampaignSpec,
                   LaunchPriority, LaunchRequest, PolicyResult, WorkflowConfig, WorkflowReporter)
from gpu_policy import GpuUsagePolicy, LLMStartPolicy, local_model_limit
from gpu_solver import use_gpu, usage_report, gpu_reading
from pipeline import PREVIOUS, retry_prompt
from schemas import JobSpec, ResultRecord
from stage_schemas import RunSettings, StageRecord
from stages import (design_hint, design_stage, finalize_result, length_hint, setup_hint, setup_stage, solve_stage)

TABLE_PATH = pathlib.Path(__file__).parent / "value_table.json"
MODES = ("static", "rules", "llm", "mixed")
LLM_MODES = ("llm", "mixed")
STAGES = ("design", "setup", "solve")
AUCAM_DIMS = ("cloud_tokens", "local_tokens", "cpu_hours", "gpu_hours")   # what AuCaM's own budget accounts;
# "usd" (cloud dollars) is enforced by the controller from the ledger and is never handed to AuCaM
RESULT_STAGE = {"design": "design", "setup": "setup", "solve": "simulate"}   # the stage names of a ResultRecord


_ASYNC = {"depth": 0, "create": None, "path": None}


@contextlib.contextmanager
def asyncflow_dir(path):
    """Keep radical.asyncflow's `asyncflow.session.<id>` folders under `path` instead of the current folder.

    AuCaM creates its WorkflowEngine without a work_dir, so asyncflow writes its session folder (task stdout and
    stderr files, telemetry) into whatever folder the process was started from. While this is active,
    WorkflowEngine.create gets work_dir=path unless the caller passes one. Nested use keeps the outermost path,
    and the original create is put back when the outermost block exits."""
    from radical.asyncflow import WorkflowEngine
    if _ASYNC["depth"] == 0:
        path = pathlib.Path(path).resolve()
        path.mkdir(parents=True, exist_ok=True)
        original = WorkflowEngine.__dict__["create"]
        make = original.__func__

        async def create(cls, *args, **kw):
            kw.setdefault("work_dir", str(_ASYNC["path"]))
            return await make(cls, *args, **kw)

        _ASYNC.update(create=original, path=path)
        WorkflowEngine.create = classmethod(create)
    _ASYNC["depth"] += 1
    try:
        yield _ASYNC["path"]
    finally:
        _ASYNC["depth"] -= 1
        if _ASYNC["depth"] == 0:
            WorkflowEngine.create = _ASYNC["create"]


def load_table(table=None):
    """The value table: None for value_table.json, a path, or a dict (copied). Checks the run settings. The
    step 9 blocks (bounds, controller, goal) are optional: a table without them gets the defaults of
    controller_llm, and a table with them is merged over those key by key."""
    if table is None:
        table = TABLE_PATH
    if not isinstance(table, dict):
        table = json.loads(pathlib.Path(table).read_text())
    table = copy.deepcopy(table)
    RunSettings.model_validate(table["settings"])
    for key in ("rerun", "rules", "parallel", "capacity", "claims", "limits"):
        if key not in table:
            raise ValueError(f"value table has no {key!r}")
    for key in ("parallel", "claims", "limits"):
        missing = [s for s in STAGES if s not in table[key]]
        if missing:
            raise ValueError(f"value table {key!r} has no entry for {missing}")
    table["bounds"] = {**copy.deepcopy(C.DEFAULT_BOUNDS), **C.clean(table.get("bounds"))}
    table["controller"] = {**copy.deepcopy(C.DEFAULT_CONTROLLER), **C.clean(table.get("controller"))}
    table["goal"] = {**C.DEFAULT_GOAL, **C.clean(table.get("goal"))}
    return table


class CancelBoard:
    """Which designs are cancelled. Thread-safe: the stage functions read it from worker threads."""

    def __init__(self):
        self._lock = threading.Lock()
        self._why = {}
        self._all = None

    def cancel(self, design_id, why="cancel requested"):
        with self._lock:
            self._why[design_id] = why

    def stop(self, why="campaign stop requested"):
        with self._lock:
            self._all = why

    def reason(self, design_id):
        with self._lock:
            return self._why.get(design_id) or self._all

    def watcher(self, design_id):
        """A cancel argument for the stage functions (see pipeline.stop_reason)."""
        return lambda: self.reason(design_id)


# ---------------- decisions ----------------
@dataclass
class Action:
    kind: str                  # next, rerun, stop, done (and in the llm log: none, defaults)
    stage: str | None = None   # next, rerun: the stage to launch
    hint: str | None = None
    why: str = ""


@dataclass
class DesignState:
    job: JobSpec
    launches: dict = field(default_factory=lambda: {s: 0 for s in STAGES})
    reruns: int = 0
    records: list = field(default_factory=list)          # StageRecords, oldest first
    design: StageRecord | None = None                    # the valid design the next setup works on
    setup: StageRecord | None = None                     # the accepted face choice the next solve uses
    failed_shas: set = field(default_factory=set)        # scripts that led to a rerun
    failed_choices: list = field(default_factory=list)   # face choices that failed a solve, on the current design
    last_failure: ResultRecord | None = None
    local_tokens: int = 0
    result: ResultRecord | None = None
    terminal: bool = False
    # step 9 (llm and mixed)
    inflight: str | None = None          # the stage of the launch that is queued or running for this design
    awaiting: dict | None = None         # the controller call that decides this design now
    refines: int = 0
    refining: bool = False               # a refine solve is in flight: if it fails the best solve stands
    best_solve: StageRecord | None = None    # the solve record of the best fidelity so far (the latest at a tie)
    cancelled: bool = False              # cancel or campaign end asked while a launch was in flight
    discarded: bool = False
    disposition: str | None = None       # kept, failed, cancelled, discarded
    parent: str | None = None            # launch_variant from_parent: the design this one fixes
    node_floor: int | None = None        # a refine failed on the mesh node limit at this max_nodes: more is needed
    failed_resolve: dict | None = None   # refines that failed since the last good solve: how often, and the last one


def read_script(path):
    try:
        return pathlib.Path(path).read_text()
    except (OSError, TypeError):
        return None


def rules_action(st: DesignState, rec: StageRecord, rules: dict) -> Action:
    """What the rules-only controller does after a failed stage. Pure: reads the design state and the failed
    stage record, returns an Action (rerun or stop). A reason that a new design could cure (run_job's
    geometry_fault: a missing interface, a failed face list, a failed mesh) reruns the design with the same
    retry text run_job uses; a rejected or unreadable setup answer, or a solver failure that a new face choice
    could cure, reruns the setup. A model error, a timeout and anything else stop."""
    if st.reruns >= rules["rerun_cap"]:
        return Action("stop", why=f"rerun cap of {rules['rerun_cap']} reached")
    if st.local_tokens > rules["design_token_cap"]:
        return Action("stop", why=f"design used {st.local_tokens} local tokens, cap {rules['design_token_cap']}")
    if rec.stage == "design":
        script = read_script(rec.script_path)
        if rec.reason == "builder_length" or script is None:
            return Action("rerun", "design", length_hint(), f"design failed: {rec.reason}")
        return Action("rerun", "design", design_hint(script, rec.error), f"design failed: {rec.reason}")
    if rec.signals.get("geometry_fault"):
        script = read_script(st.design.script_path if st.design else None)
        if script is None:
            return Action("stop", why="geometry fault but the design script is missing")
        return Action("rerun", "design", retry_prompt(script, rec.error), f"geometry fault: {rec.reason}")
    if rec.stage == "setup" and rec.reason == "invalid_choice":
        return Action("rerun", "setup", setup_hint(rec.error), "setup: invalid_choice")
    if rec.stage == "solve" and rec.reason == "simulation" and rec.signals.get("fixable_by_setup"):
        return Action("rerun", "setup", setup_hint(rec.error), "solve failed, a new face choice could cure it")
    return Action("stop", why=f"no rule for reason {rec.reason!r} at stage {rec.stage}")


def _priority(name):
    if name == "high":
        return LaunchPriority.HIGH
    if name == "low":
        return getattr(LaunchPriority, "LOW", LaunchPriority.NORMAL)
    return LaunchPriority.NORMAL


def _what_happened(row):
    """'design D1 solve (launch 2) succeeded' from a decision row's `after` block."""
    a = row.get("after")
    if not a:
        return None
    stage = {"design": "design", "setup": "face setup", "solve": "solve"}.get(a["stage"], a["stage"])
    word = {"success": "succeeded", "failed": f"failed ({a['reason']})", "cancelled": "was cancelled"}.get(
        a["status"], a["status"])
    return f"{row['design_id']}: {stage} (try {a['launch_no']}) {word}"


def _action_text(a):
    """One validated model action as a plain phrase."""
    kind, did = a.get("action"), a.get("design_id")
    over = a.get("settings") or {}
    extra = ""
    if over:
        extra = " with " + ", ".join(f"{k} {v}" for k, v in over.items())
    if kind == "stop":
        return "stop the campaign"
    if kind == "keep":
        return f"keep {did}'s result as it is"
    if kind == "cancel":
        return f"discard {did}"
    if kind == "rerun":
        where = {"design": "the design step", "setup": "the face setup"}.get(a.get("from_stage"), a.get("from_stage"))
        return f"redo {did} from {where}{extra}"
    if kind == "refine":
        return f"solve {did} again{extra}"
    if kind == "launch_variant":
        if a.get("mode") == "from_parent":
            return f"start a new design that fixes {a.get('parent_id')}{extra}"
        return f"start a fresh design from the same brief{extra}"
    return str(kind)


def narrate(row):
    """Plain-language lines for one decision row: what happened, who decided, what was decided and why.
    Works for every mode, from the rows written by _log and _log_llm."""
    lines = []
    act, decider = row.get("action") or {}, str(row.get("decider") or "")
    who = {"llm": "The LLM", "rules": "The rules", "code": "The code"}.get(decider, None)
    if row.get("controller") and row["controller"].get("kind") == "start":
        applied = row.get("applied") or []
        d = applied[0]["defaults"] if applied and "defaults" in applied[0] else {}
        if decider == "llm" and d:
            parts = [f"{stage} {k} {v}" for stage, s in d.items() for k, v in s.items()]
            lines.append("Start of campaign: the LLM picked its first-launch settings: " + "; ".join(parts) + ".")
        elif decider == "llm":
            lines.append("Start of campaign: the LLM kept the table's default settings.")
        else:
            lines.append(f"Start of campaign: the LLM could not be used ({decider.replace('fallback: ', '')}), "
                         "so the table's default settings are used.")
        return lines
    seen = _what_happened(row)
    if row.get("after") is None:
        seen = "You sent a message" if (row.get("controller") or {}).get("kind") == "user" else "A resource went idle"
    if decider.startswith("fallback"):
        reason = decider[len("fallback: "):].replace(" -> rules", "")
        who_line = f"The LLM could not decide ({reason})"
        tail = "so the rules took over" if "-> rules" in decider else "so nothing was changed"
        lines.append(f"{seen}. {who_line}, {tail}: {act.get('why') or 'no change'}.")
    elif decider == "llm":
        applied, rejected = row.get("applied") or [], row.get("rejected") or []
        if applied:
            todo = "; ".join(_action_text(a) for a in applied)
            lines.append(f"{seen}. The LLM decided to {todo}.")
            for a in applied:
                if a.get("why"):
                    lines.append(f"    why: {a['why']}")
                if a.get("advice"):
                    lines.append(f"    advice passed on: {a['advice']}")
        else:
            lines.append(f"{seen}. The LLM decided: {act.get('why') or 'nothing to do'}.")
        for r in rejected:
            what = _action_text(r["action"]) if isinstance(r.get("action"), dict) and "action" in r["action"] \
                else "an action"
            lines.append(f"    not allowed: {what} ({'; '.join(r.get('reasons') or r.get('note') or [])})")
        rw = row.get("rules_would")
        if rw and rw.get("kind") not in (None, "done") and applied:
            lines.append(f"    (the rules alone would have chosen: {rw['kind']} {rw.get('stage') or ''}".rstrip() + ")")
    else:
        kind, stage = act.get("kind"), act.get("stage")
        what = {"next": f"go on to {stage}", "rerun": f"try {stage} again", "stop": "stop working on this design",
                "done": "finish this design"}.get(kind, str(kind))
        by = (who or "The controller")
        lines.append(f"{seen}. {by} decided to {what}: {act.get('why') or ''}.")
    return lines


STAGE_WORDS = {"design": "CAD creation", "setup": "face selection", "solve": "simulation"}


def _sw(stage):
    return STAGE_WORDS.get(stage, str(stage))


def _seen(row):
    """What just ended, with its reason: 'CAD creation failed (gate) - no valid solid', 'simulation succeeded'."""
    a = row.get("after")
    if not a:
        return ""
    w = _sw(a["stage"])
    if a["status"] == "failed":
        err = [ln.strip() for ln in str((row.get("snapshot") or {}).get("error") or "").splitlines() if ln.strip()]
        return f"{w} failed ({a['reason']})" + (f" - {err[0][:120]}" if err else "")
    if a["status"] == "cancelled":
        return f"{w} was cancelled"
    return f"{w} succeeded"


def _parts(head, *rest):
    """head, then each non-empty part after ': ' or '; '."""
    rest = [r for r in rest if r]
    return head + (": " + "; ".join(rest) if rest else "")


def _rule_line(did, act, seen, who=""):
    """One plain line for a next / rerun / stop / done action. who: a prefix such as 'LLM'."""
    kind, stage, why = act.get("kind"), act.get("stage"), act.get("why") or ""
    pre = f"{who}: " if who else ""
    if kind == "next":
        return _parts(f"moved {did} to {_sw(stage)}", seen)
    if kind == "rerun":
        return _parts(f"sent {did} back to {_sw(stage)}", seen, pre + why)
    if kind == "stop":
        return _parts(f"stopped {did}", seen, pre + why)
    if kind == "done":
        return _parts(f"finished {did}", pre + why)
    return _parts(f"{did}: {kind}", seen, pre + why)


def simple_lines(row):
    """The shortest useful lines for one decision row: 'started D1 on CAD creation', 'moved D1 to simulation',
    'sent D1 back to CAD creation', 'stopped D1', 'finished D1', each with the reason. Works for every mode.
    A new variant's start line is written where the variant is created, and an idle decision that does
    nothing writes no line."""
    did, act = row.get("design_id"), row.get("action") or {}
    decider, seen = str(row.get("decider") or ""), _seen(row)
    if row.get("controller") and row["controller"].get("kind") == "start":
        return narrate(row)
    if "applied" not in row:                       # a rules or static row
        return [_rule_line(did, act, seen, "rules" if decider == "rules" else "")]
    applied = row.get("applied") or []
    if decider.startswith("fallback"):
        reason = decider[len("fallback: "):].replace(" -> rules", "")
        who = f"LLM unavailable ({reason}), rules" if "-> rules" in decider else f"LLM unavailable ({reason})"
        return [_rule_line(did, act, seen, who)] if did else []
    lines = []
    for x in applied:
        k, xid, why = x.get("action"), x.get("design_id") or did, x.get("why") or ""
        pre = "LLM: " + why if why else "LLM"
        over = x.get("settings") or {}
        extra = (" (" + ", ".join(f"{a} {b}" for a, b in over.items()) + ")") if over else ""
        if k == "keep":
            lines.append(_parts(f"finished {xid}", pre))
        elif k == "rerun":
            lines.append(_parts(f"sent {xid} back to {_sw(x.get('from_stage'))}{extra}", seen, pre))
        elif k == "refine":
            lines.append(_parts(f"re-running {xid} on simulation{extra}", pre))
        elif k == "cancel":
            lines.append(_parts(f"dropped {xid}", pre))
        elif k == "stop":
            lines.append(_parts("stopping the campaign", pre))
    if not applied and did and row.get("after"):
        lines.append(_rule_line(did, act, seen, "LLM"))
    return lines


def _fix_order(call):
    """The ids of the fix candidates the model was shown at this call, closest first."""
    return [x["design"] for x in (call.get("snapshot") or {}).get("fix_candidates") or []]


class StageController(CampaignController):
    """Launches the stages of every design and decides what follows each stage. See the module docstring."""

    def __init__(self, jobs, *, mode="rules", table=None, workdir="runs/step7", board=None, name="exec",
                 spending=None, echo=False, user_feed=None, variant_planner=None):
        super().__init__(launch=[])
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.echo, self.t0 = echo, time.time()
        self.user_feed = user_feed if user_feed is not None else queue.Queue()   # the operator's typed lines
        self.user_pending, self.user_notes, self.user_call = [], [], None
        if len({j.design_id for j in jobs}) != len(jobs):
            raise ValueError("two jobs have the same design_id")
        self.mode, self.campaign_name, self.board = mode, name, board
        self.table = load_table(table)
        self.settings = RunSettings.model_validate(self.table["settings"])
        self.workdir = pathlib.Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.designs = {j.design_id: DesignState(job=j) for j in jobs}
        self.pending: list[LaunchRequest] = []
        self.pending_ids: list[tuple] = []      # (design_id, stage) of each pending request
        self.decisions: list[dict] = []
        self.started = False
        self.lost = 0
        # step 9
        self.cfg, self.goal, self.bounds = self.table["controller"], self.table["goal"], self.table["bounds"]
        self.spending = dict(spending or {})
        self.full_control = mode == "llm" and bool(self.cfg.get("llm_control"))   # the LLM decides, without caps
        self.scheduler = None
        self.on_cpu = set()                     # launch keys of the solves sent to CalculiX (gpu_policy.py)
        self.ended = False
        self.end_reason = None
        self.ready = mode != "llm"              # llm waits for the start-of-campaign settings before launching
        self.defaults = {}                      # stage -> settings the start call chose (llm)
        self.calls = []                         # controller calls in flight
        self.start_call = None
        self.idle_call = None
        self.last_idle = 0.0
        self.n_calls = 0
        self.fallbacks = 0
        self.signatures = set()
        self.variant_n = 0
        self.variant_planner = variant_planner      # step 10: (history, advice) -> PlanItem
        self.n_plans = 0
        self.plan_failures = 0                      # in a row
        self.pool = None
        if mode in LLM_MODES:
            if not jobs:
                raise ValueError("no jobs")
            if not self.spending:
                raise ValueError(f"mode {mode!r} needs a spending budget: the campaign ends on requirements met "
                                 "or compute out, so compute must have a limit")
            if len({j.requirements.model_dump_json() for j in jobs}) > 1:
                raise ValueError("the LLM controller scores one brief per campaign, and the jobs' requirements differ: "
                                 "run one campaign per case (step9_test.py run does this for llm and mixed)")
            self.template = jobs[0]
            self.limits = C.limits_from_job(jobs[0])
            self.brief = C.brief_from_job(jobs[0])
            self.objectives, self.tbounds = C.objectives_from_config()
            self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="controller")

    def shutdown(self):
        """Release the worker threads. A call still waiting on the network ends at its own time limit."""
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
        if self.scheduler is not None:
            self.scheduler.pool.shutdown(wait=False, cancel_futures=True)

    # ---- launching ----
    def _rules_step(self, st, stage):
        """The temperature step the rules mode takes on a rerun: a little higher per rerun."""
        if not st.reruns or stage == "solve":
            return {}
        step = self.table["rerun"]
        if stage == "setup":
            t = self.settings.setup_temperature + step["setup_temperature_step"] * st.reruns
            return {"setup_temperature": round(min(t, 1.0), 3)}
        t = self.settings.design_temperature + step["design_temperature_step"] * st.reruns
        return {"design_temperature": round(min(t, 1.0), 3)}

    def _settings_for(self, st, stage, overrides=None):
        """The run settings of one launch: the table's, then (rules) the rerun step or (llm) the start call's
        defaults, then the launch's own overrides."""
        upd = {}
        if self.mode == "rules":
            upd.update(self._rules_step(st, stage))
        if self.mode in LLM_MODES:
            upd.update(self.defaults.get(stage, {}))
        upd.update(overrides or {})
        if not upd:
            return self.settings
        return RunSettings.model_validate({**self.settings.model_dump(), **upd})

    def _request(self, st, stage, hint=None, priority=LaunchPriority.NORMAL, overrides=None):
        settings = self._settings_for(st, stage, overrides)
        st.launches[stage] += 1
        st.inflight = stage
        self.signatures.add(C.launch_signature(st.job.design_id, stage, settings.model_dump(), hint))
        ctx = {"campaign": self.campaign_name, "design_id": st.job.design_id, "stage": stage,
               "job": st.job.model_dump(mode="json"), "settings": settings.model_dump(),
               "hint": hint, "workdir": str(self.workdir), "launch_no": st.launches[stage],
               "requested_at": time.time(),
               "try_dir": st.design.try_dir if stage != "design" and st.design else None}
        if stage == "solve":
            s = st.setup
            ctx.update(choice=s.choice, setup_dir=s.setup_dir, view_path=s.view_path, setup_warnings=s.warnings)
        resources = dict(self.table["claims"][stage])
        if stage == "solve" and settings.solver_threads > 1:
            resources["cpus"] = max(resources.get("cpus", 1), settings.solver_threads)
        return LaunchRequest.make(stage, priority, context=ctx, requester=f"controller.{self.mode}",
                                  spending_limit=dict(self.table["limits"][stage]), resources=resources)

    def _queue(self, st, stage, **kw):
        self.pending.append(self._request(st, stage, **kw))
        self.pending_ids.append((st.job.design_id, stage))

    def decide(self, obs):
        result = PolicyResult()
        if self.mode in LLM_MODES:
            self._collect()
            self._begin()
            if self.ready and not self.started and not self.ended:
                self.started = True
                result.launch_requests += [self._request(st, "design") for st in self.designs.values()]
                self._event([f"queued {d} for CAD creation" for d in self.designs])
            self._user_check()
            self._idle_check()
        elif not self.started:
            self.started = True
            result.launch_requests += [self._request(st, "design") for st in self.designs.values()]
            self._event([f"queued {d} for CAD creation" for d in self.designs])
        result.launch_requests += self.pending
        self.pending = []
        self.pending_ids = []
        result.terminate = self.is_goal_reached()
        return result

    def all_terminal(self):
        return all(st.terminal for st in self.designs.values())

    def is_goal_reached(self):
        if self.mode in LLM_MODES:
            return self.ended and self.all_terminal()
        return self.all_terminal()

    # ---- results ----
    def on_complete(self, result):
        super().on_complete(result)
        score = result.final_score if isinstance(result.final_score, dict) else {}
        st = self.designs.get(score.get("design_id"))
        if st is None:
            self.lost += 1
            return
        st.inflight = None
        if score.get("status") == "running" or not score.get("record_path"):
            # the workflow ended without its stage record: it crashed, or AuCaM cancelled it
            stage = RESULT_STAGE.get(score.get("stage"), "design")
            self._end_with(st, ResultRecord(
                design_id=st.job.design_id, round=st.job.round, status="failed", stage=stage,
                reason="workflow_error",
                error=f"the {score.get('stage')} workflow ended without a stage record (returncode {result.returncode})"))
            return
        try:
            rec = StageRecord.model_validate_json(pathlib.Path(score["record_path"]).read_text())
        except (OSError, ValueError) as e:
            self._end_with(st, ResultRecord(
                design_id=st.job.design_id, round=st.job.round, status="failed",
                stage=RESULT_STAGE.get(score.get("stage"), "design"),
                reason="workflow_error", error=f"stage record unreadable: {e!r}"[:1500]))
            return
        self._advance(st, rec)

    def _end_with(self, st, base):
        """The design ends with `base` (a crash): in the LLM modes with its best solve if it has one."""
        st.last_failure = base
        row = {"ts": round(time.time(), 3), "mode": self.mode, "design_id": st.job.design_id, "after": None,
               "action": {"kind": "stop", "stage": None, "hint": False, "why": base.error}, "decider": "crash"}
        self.decisions.append(row)
        with open(self.workdir / "decisions.jsonl", "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        self._both(f"stopped {st.job.design_id}: its {base.stage} workflow crashed before it wrote a stage record "
                   f"({str(base.error)[:200]}); nothing was decided")
        if self.mode in LLM_MODES:
            self._settle(st)
        else:
            self._finish(st, base)

    def _advance(self, st, rec):
        st.records.append(rec)
        st.local_tokens += rec.spend.local_tokens
        self._event(f"AuCaM: {st.job.design_id} {_sw(rec.stage)} finished ({rec.status}, "
                    f"{sum(rec.seconds.values()):.0f}s)")
        llm_mode = self.mode in LLM_MODES
        if llm_mode and (st.cancelled or self.ended):
            self._log(st, rec, Action("done", why="cancelled" if st.cancelled else f"campaign ended: {self.end_reason}"))
            return self._settle(st, rec)
        if rec.status == "cancelled":
            self._log(st, rec, Action("done", why="cancelled"))
            if llm_mode:
                return self._settle(st, rec)
            return self._finish(st, ResultRecord.model_validate(rec.result))
        if rec.status == "success" and rec.stage == "solve":
            if llm_mode:
                st.failed_resolve = None
                return self._solved(st, rec)
            self._log(st, rec, Action("done", why="simulation ran"))
            return self._finish(st, ResultRecord.model_validate(rec.result))
        if rec.status == "success" and rec.stage == "setup":         # faces accepted by the code check
            if rec.choice in st.failed_choices and not self.full_control:
                self._log(st, rec, Action("stop", why="repeated_choice: the rerun chose faces that already failed "
                                                      "to solve on this design"))
                return self._finish(st, st.last_failure)
            st.setup = rec
            self._log(st, rec, Action("next", "solve", why="setup succeeded"))
            self._queue(st, "solve", priority=LaunchPriority.HIGH)
            return None
        if rec.status == "success":                                  # a valid design
            if rec.script_sha in st.failed_shas and not self.full_control:
                self._log(st, rec, Action("stop", why="repeated_design: the rerun made the same script again"))
                return self._finish(st, st.last_failure)
            st.design, st.setup, st.failed_choices, st.failed_resolve = rec, None, [], None
            self._log(st, rec, Action("next", "setup", why="design succeeded"))
            self._queue(st, "setup", priority=LaunchPriority.HIGH)
            return None
        self._failure(st, rec)

    def _failure(self, st, rec):
        st.last_failure = ResultRecord.model_validate(rec.result)
        if self.mode in LLM_MODES:
            if st.refining and rec.stage == "solve":                 # a failed refine: the best solve stands
                if "mesh too fine" in (rec.error or "") and rec.settings.max_nodes:
                    st.node_floor = rec.settings.max_nodes
                error = rec.error or rec.reason or ""
                # of "mesh too fine" keep the node counts only: the rest of that text blames short edges
                error = error.split(". ")[0] if "mesh too fine" in error else error[-300:]
                st.failed_resolve = {"times": (st.failed_resolve or {}).get("times", 0) + 1, "fidelity": rec.fidelity,
                                     "max_nodes": rec.settings.max_nodes, "error": error}
                st.refining = False
                self._log(st, rec, Action("done", why="refine failed: the best earlier solve stands"))
                return self._settle(st, rec)
            if rec.stage == "solve" and rec.choice is not None:
                st.failed_choices.append(rec.choice)
            if self.mode == "mixed" and self._routine(st, rec):
                action = self.decide_action(st, rec)
                self._log(st, rec, action, decider="rules")
                return self._apply_rules_action(st, rec, action)
            return self._ask(st, rec)
        action = self.decide_action(st, rec)
        self._log(st, rec, action)
        if rec.stage == "solve" and rec.choice is not None:
            st.failed_choices.append(rec.choice)
        if action.kind != "rerun":
            return self._finish(st, st.last_failure)
        self._rerun(st, rec, action.stage, action.hint)
        return None

    def _rerun(self, st, rec, stage, hint, overrides=None, priority=LaunchPriority.NORMAL, rules_step=False):
        """Retry `stage` of a failed design: clear what the stage replaces and queue the launch."""
        st.reruns += 1
        if stage == "design":
            sha = rec.script_sha if rec.stage == "design" else (st.design.script_sha if st.design else None)
            if sha:
                st.failed_shas.add(sha)
            st.design = st.setup = None
        elif stage == "setup":
            st.setup = None
        if rules_step and self.mode == "mixed":
            overrides = {**self._rules_step(st, stage), **(overrides or {})}
        self._queue(st, stage, hint=hint, priority=priority, overrides=overrides)

    def decide_action(self, st, rec) -> Action:
        """After a failed stage in static and rules modes, and for the routine failures of mixed mode."""
        if self.mode == "static":
            return Action("stop", why="static mode: no reruns")
        return rules_action(st, rec, self.table["rules"])

    def _apply_rules_action(self, st, rec, action):
        if action.kind != "rerun":
            return self._settle(st, rec)
        return self._rerun(st, rec, action.stage, action.hint, rules_step=True)

    def _finish(self, st, base, disposition=None):
        st.result = finalize_result(st.job, base, st.records)
        st.terminal = True
        st.disposition = disposition or {"success": "kept"}.get(base.status, base.status)
        d = self.workdir / st.job.design_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(st.result.model_dump_json(indent=2))

    def _cancelled_result(self, st, why):
        stage = "design" if st.design is None else ("setup" if st.setup is None else "simulate")
        return ResultRecord(
            design_id=st.job.design_id, round=st.job.round, status="cancelled", stage=stage,
            reason=f"campaign_{why}", resume_at=PREVIOUS[stage],
            error=f"the campaign ended ({why}) before {stage}")

    def close_unfinished(self, why):
        """Designs still open when the campaign ended (spending limit, idle, stop): a cancelled record each,
        naming the stage that did not run. A design that has a solve returns its best solve instead, and one that
        was waiting for a decision returns its last failure."""
        for st in self.designs.values():
            if st.terminal:
                continue
            if st.best_solve is not None or (st.awaiting is not None and st.last_failure is not None):
                self._settle(st, why=why)
            else:
                self._finish(st, self._cancelled_result(st, why))

    # ---- logging ----
    def _stats(self, st, rec):
        return {"reruns": st.reruns, "launches": dict(st.launches), "local_tokens": st.local_tokens,
                "seconds": rec.seconds, "fidelity": rec.fidelity, "signals": rec.signals,
                "warnings": rec.warnings[:5], "spend": rec.spend.model_dump(),
                "error": (rec.error or "")[:300] or None}

    def _write_row(self, row):
        self.decisions.append(row)
        with open(self.workdir / "decisions.jsonl", "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        self._say(narrate(row))
        self._event(simple_lines(row))

    def _event(self, lines):
        """The short status lines (started, moved, stopped, finished, each with its reason): <workdir>/events.txt,
        and the screen when echo is on."""
        if isinstance(lines, str):
            lines = [lines]
        if not lines:
            return
        stamp = f"[{time.time() - self.t0:6.1f}s] "
        text = "".join(stamp + ln + "\n" for ln in lines)
        with open(self.workdir / "events.txt", "a") as f:
            f.write(text)
        if self.echo:
            print(text, end="", flush=True)

    def _both(self, text):
        """A line for both logs: the short one and the detailed one."""
        self._say(text)
        self._event(text)

    def _say(self, lines):
        """Detailed plain-language log of the decisions, with the model's reasons and advice: <workdir>/decisions.txt."""
        if isinstance(lines, str):
            lines = [lines]
        stamp = f"[{time.time() - self.t0:6.1f}s] "
        text = ""
        for ln in lines:
            if ln.startswith("    "):                    # a detail line: indented under the sentence above
                text += " " * len(stamp) + ln.strip() + "\n"
            else:
                text += stamp + ln + "\n"
        with open(self.workdir / "decisions.txt", "a") as f:
            f.write(text)

    def _log(self, st, rec, action, **extra):
        row = {"ts": round(time.time(), 3), "mode": self.mode, "design_id": st.job.design_id,
               "after": {"stage": rec.stage, "status": rec.status, "reason": rec.reason, "launch_no": rec.launch_no},
               "snapshot": self._stats(st, rec),
               "action": {"kind": action.kind, "stage": action.stage, "hint": action.hint is not None,
                          "why": action.why}, **extra}
        self._write_row(row)

    def get_summary(self):
        return {"mode": self.mode, "decisions": len(self.decisions), "unmatched_completions": self.lost,
                "controller_calls": self.n_calls, "fallbacks": self.fallbacks, "end_reason": self.end_reason,
                "designs": {did: {"status": st.result.status if st.result else None,
                                  "reason": st.result.reason if st.result else None,
                                  "disposition": st.disposition,
                                  "launches": dict(st.launches), "reruns": st.reruns}
                            for did, st in self.designs.items()}}

    # =====================================================================================================
    # Steps 9: the LLM and mixed modes
    # =====================================================================================================
    # ---- reading the state ----
    def _ledger(self, fn, default):
        for k in range(4):                # a row being written while we read can be cut off: read again
            try:
                return fn()
            except ValueError:
                time.sleep(0.05 * (k + 1))
        return default

    def _spent(self):
        """What the campaign has used so far, in the dimensions of its spending limits, from the ledger."""
        t = self._ledger(lambda: ledger.totals(run_id=self.campaign_name), {})
        return {"local_tokens": t.get("local_tokens", 0), "cloud_tokens": t.get("cloud_tokens", 0),
                "cpu_hours": t.get("cpu_core_s", 0.0) / 3600, "gpu_hours": t.get("gpu_s", 0.0) / 3600,
                "usd": t.get("usd", 0.0)}

    def _controller_usd(self):
        rows = self._ledger(lambda: ledger.rows(run_id=self.campaign_name, role="controller", kind="llm"), [])
        return ledger.total(rows)["usd"]

    def _budget_left(self):
        """Is there room for one more launch: every limited dimension is under 98% used."""
        if not self.spending:
            return True
        spent = self._spent()
        return all(spent.get(k, 0) < 0.98 * v for k, v in self.spending.items() if v)

    def _budget(self):
        spent = self._spent()
        return {"spending": self.spending,
                "spent": {k: round(spent.get(k, 0), 4) for k in self.spending},
                "remaining_fraction": {k: round(max(0.0, 1 - spent.get(k, 0) / v), 3)
                                       for k, v in self.spending.items() if v},
                "controller_usd": round(self._controller_usd(), 5),
                "decisions_left": max(0, self.cfg["max_decisions"] - self.n_calls)}

    def _usage(self):
        """The live GPU reading the controller LLM gets with each decision (None without one)."""
        if not use_gpu():
            return None
        running = [d.inflight for d in self.designs.values()]
        return usage_report(running.count("solve"), any(s in ("design", "setup") for s in running))

    def _resources(self):
        if self.full_control:
            return {"in_flight": {s: sum(1 for d in self.designs.values() if d.inflight == s) for s in STAGES},
                    "local_model_limit": local_model_limit(self.table), "cpu_cores": os.cpu_count(),
                    "usage": gpu_reading() if use_gpu() else None}
        return {"in_flight": {s: sum(1 for d in self.designs.values() if d.inflight == s) for s in STAGES},
                "parallel": self.table["parallel"], "claims": self.table["claims"],
                "gpu_slots": self.table["capacity"].get("gpus"), "cpu_cores": os.cpu_count(),
                "usage": self._usage()}

    def _state(self, st):
        if st.terminal:
            return st.disposition or "done"
        if st.awaiting is not None:
            return "deciding"
        if st.inflight:
            return f"running:{st.inflight}"
        return "idle"

    def _rows(self):
        rows = []
        for did, st in self.designs.items():
            b = st.best_solve
            rows.append({"design_id": did, "state": self._state(st), "status": "success" if b is not None else "none",
                         "fidelity": b.fidelity if b is not None else None,
                         "metrics": ((b.result or {}).get("metrics") or {}) if b is not None else {},
                         "discarded": st.discarded, "warnings": len(b.warnings) if b is not None else 0,
                         "parent": st.parent, "failed_resolve": st.failed_resolve})
        return rows

    def _view(self, st, kind):
        designs = {}
        for did, d in self.designs.items():
            designs[did] = {"state": self._state(d), "solved": d.best_solve is not None, "discarded": d.discarded,
                            "terminal": d.terminal, "deciding": d.awaiting is not None, "inflight": d.inflight,
                            "has_design": d.design is not None, "has_choice": d.setup is not None,
                            "reruns": d.reruns, "refines": d.refines, "local_tokens": d.local_tokens,
                            "fixes": sum(1 for o in self.designs.values() if o.parent == did)}
        return {"kind": kind, "trigger": st.job.design_id if st is not None else None, "ended": self.ended,
                "gpu_free": self._gpu_free(), "free": self.full_control,
                "n_designs": len(self.designs) + len(self._planning()), "budget_left": self._budget_left(),
                "bounds": self.bounds,
                "caps": {"rerun_cap": self.table["rules"]["rerun_cap"], "refine_cap": self.cfg["refine_cap"],
                         "fix_cap": self.cfg["fix_cap"], "design_token_cap": self.table["rules"]["design_token_cap"],
                         "max_designs": self.cfg["max_designs"]},
                "designs": designs}

    def _focus(self, st, rec):
        out = {"design_id": st.job.design_id, "stage": rec.stage, "status": rec.status, "reason": rec.reason,
               "launch_no": rec.launch_no, "seconds": rec.seconds, "fidelity": rec.fidelity,
               "error": (rec.error or "")[-600:] or None, "warnings": rec.warnings[:5], "signals": rec.signals,
               "mesh": rec.mesh or None, "interface_faces": rec.interface_faces or None}
        g = rec.geometry or (st.design.geometry if st.design is not None else {}) or {}
        out["geometry"] = {k: g[k] for k in ("bbox_mm", "volume_mm3", "n_faces", "n_cylinders") if k in g}
        if rec.stage == "solve" and rec.status == "success":
            metrics = (rec.result or {}).get("metrics") or {}
            out["metrics"] = {k: v for k, v in metrics.items() if v is not None}
            out["limits_report"] = C.limit_report(metrics, self.limits, rec.fidelity)
        out["this_design"] = {
            "reruns": st.reruns, "rerun_cap": self.table["rules"]["rerun_cap"], "refines": st.refines,
            "refine_cap": self.cfg["refine_cap"], "launches": dict(st.launches), "local_tokens": st.local_tokens,
            "failed_choices": st.failed_choices[-3:], "failed_scripts": len(st.failed_shas), "parent": st.parent,
            "refine_needs_max_nodes_above": st.node_floor,
            "history": [{"stage": r.stage, "launch_no": r.launch_no, "status": r.status, "reason": r.reason,
                         "fidelity": r.fidelity, "seconds": round(sum(r.seconds.values()), 1)}
                        for r in st.records[-6:]]}
        return out

    def _snapshot(self, st, rec, kind, idle=None, new=None):
        if st is not None:
            focus = self._focus(st, rec)
        elif kind == "user":
            focus = {"new_operator_messages": new}
        else:
            focus = {"idle": idle}
        return C.build_snapshot(
            kind=kind, focus=focus, rows=self._rows(), limits=self.limits, objectives=self.objectives,
            tbounds=self.tbounds, goal_k=self.goal["feasible_designs"], budget=self._budget(),
            resources=self._resources(), legal=C.legal_actions(self._view(st, kind)), bounds=self.bounds,
            brief=self.brief, user=self.user_notes[-10:])

    # ---- the model calls ----
    def _can_call(self, force=False):
        """A reason the model may not be called now, or None. The operator's messages are never refused (force)."""
        if force:
            return None
        if self.n_calls >= self.cfg["max_decisions"]:
            return f"max_decisions {self.cfg['max_decisions']} reached"
        if not self._budget_left():
            return "the compute budget (cloud dollars included) is used up"
        return None

    def _worker(self, call):
        """Runs on a pool thread. Tagged with the run only, so a design's own cost does not include the
        controller's; the controller's overhead is the ledger rows with role controller."""
        with ledger.tags(run_id=self.campaign_name, stage="controller"):
            return llm.complete(
                "controller", [{"role": "system", "content": C.system_prompt(self.full_control)},
                               {"role": "user", "content": call["text"]}],
                profile=self.settings.profile, schema=call["schema"], timeout_s=self.cfg["decide_timeout_s"])

    def _start_call(self, kind, st, snapshot, schema, rec=None, force=False):
        """(call, None) with a model call started on the pool, or (None, why) when a guard stops it."""
        why = self._can_call(force)
        if why:
            return None, why
        self.n_calls += 1
        call = {"id": self.n_calls, "kind": kind, "st": st, "rec": rec, "t0": time.time(), "snapshot": snapshot,
                "text": C.snapshot_text(snapshot["decision_point"], snapshot), "schema": schema,
                "rules_would": None, "raw": None, "dropped": False}
        call["future"] = self.pool.submit(self._worker, call)
        self.calls.append(call)
        if kind == "start":
            what = "the first-launch settings"
        elif kind == "user":
            what = "your message"
        elif kind == "idle":
            what = "what to do with idle " + "/".join((snapshot.get("focus") or {}).get("idle") or ["resources"])
        else:
            what = f"{st.job.design_id}: {_sw(rec.stage)} {rec.status}"
        self._event(f"LLM: asked the cloud model (call {call['id']}) about {what}")
        return call, None

    def _drop_call(self, call):
        call["dropped"] = True
        self.calls = [c for c in self.calls if c is not call]

    def _collect(self):
        """Take the answers of finished calls, and give up on calls that are past the time limit."""
        now = time.time()
        for call in list(self.calls):
            if call["dropped"]:
                continue
            fut = call["future"]
            if fut.done():
                self.calls = [c for c in self.calls if c is not call]
                try:
                    reply, err = fut.result(), None
                except Exception as e:             # an API error, a refusal, a time limit
                    reply, err = None, f"{type(e).__name__}: {e}"[:300]
                self._resolve(call, reply, err)
            elif now - call["t0"] > call.get("timeout", self.cfg["decide_timeout_s"]):
                self.calls = [c for c in self.calls if c is not call]
                call["dropped"] = True             # a late answer is never read: nothing reads this future again
                self._resolve(call, None, "timeout")

    def _resolve(self, call, reply, err):
        {"start": self._resolve_start, "idle": self._resolve_idle, "stage": self._resolve_stage,
         "user": self._resolve_user, "plan": self._resolve_plan}[call["kind"]](
            call, reply, err)

    def _save_call(self, call, reply, err):
        """The full snapshot and reply of a call, next to the decision log. Returns the path."""
        d = self.workdir / "controller"
        d.mkdir(parents=True, exist_ok=True)
        did = call["st"].job.design_id if call["st"] is not None else "-"
        path = d / f"{call['id']:03d}_{call['kind']}.json"
        path.write_text(json.dumps({
            "id": call["id"], "kind": call["kind"], "design_id": did, "seconds": round(time.time() - call["t0"], 2),
            "snapshot": call["snapshot"], "reply": reply.text if reply is not None else None, "error": err}, indent=1,
            default=str))
        return str(path)

    def _log_llm(self, st, rec, call, reply, err, decider, applied, rejected, action=None):
        if action is not None:
            primary = {"kind": action.kind, "stage": action.stage, "hint": action.hint is not None, "why": action.why}
        elif applied:
            a = applied[0]
            stage = a.get("from_stage") or {"refine": "solve", "launch_variant": "design"}.get(a.get("action"))
            primary = {"kind": a.get("action", "none"), "stage": stage, "hint": bool(a.get("advice")),
                       "why": a.get("why", "")}
        else:
            primary = {"kind": "none", "stage": None, "hint": False, "why": ""}
        usage = None
        if call is not None:
            usage = {"call": call["id"], "kind": call["kind"], "file": self._save_call(call, reply, err)}
            if reply is not None:
                usage.update(seconds=round(reply.seconds, 2), input_tokens=reply.input_tokens,
                             output_tokens=reply.output_tokens, usd=round(reply.usd, 6))
        row = {"ts": round(time.time(), 3), "mode": self.mode,
               "design_id": st.job.design_id if st is not None else None,
               "after": ({"stage": rec.stage, "status": rec.status, "reason": rec.reason, "launch_no": rec.launch_no}
                         if rec is not None else None),
               "snapshot": self._stats(st, rec) if rec is not None else None,
               "action": primary, "decider": decider, "proposed": call["raw"] if call is not None else None,
               "applied": applied, "rejected": rejected,
               "rules_would": call["rules_would"] if call is not None else None,
               "controller": usage, "error": err}
        if call is not None:                      # what the cloud model did, before the decision it led to
            if reply is not None:
                self._event(f"LLM: answered call {call['id']} in {reply.seconds:.1f}s "
                            f"({reply.input_tokens} tokens in, {reply.output_tokens} out, ${reply.usd:.4f})")
            else:
                self._event(f"LLM: call {call['id']} gave no usable answer ({err})")
        self._write_row(row)

    # ---- decision points ----
    def _routine(self, st, rec):
        """Mixed mode: does a rule handle this failure? (value table controller.mixed_routine)"""
        for pat in self.cfg["mixed_routine"]:
            stage, _, reason = pat.partition(":")
            if stage not in ("*", rec.stage) or reason not in ("*", rec.reason):
                continue
            return stage == "*" or st.reruns == 0
        return False

    def _note_solve(self, st, rec):
        b = st.best_solve
        if b is None or C.FIDELITY_RANK.get(rec.fidelity, 0) >= C.FIDELITY_RANK.get(b.fidelity, 0):
            st.best_solve = rec

    def _solved(self, st, rec):
        """A solve succeeded (llm, mixed): the goal check, then keep it or ask the model."""
        st.refining = False
        self._note_solve(st, rec)
        if self._check_goal():
            self._log(st, rec, Action("done", why="requirements met: the campaign ends"), decider="code")
            return None
        if self.mode == "mixed" and not C.is_flagged(self._rows(), st.job.design_id, self.limits, self.objectives,
                                                     self.tbounds):
            self._log(st, rec, Action("done", why="solve kept: not flagged"), decider="rules")
            return self._settle(st, rec)
        return self._ask(st, rec)

    def _ask(self, st, rec):
        kind = "failure" if rec.status == "failed" else "solve"
        st.awaiting = {"placeholder": True, "dropped": False}      # so that the snapshot shows it as deciding
        call, why = self._start_call("stage", st, self._snapshot(st, rec, kind), C.ReplyIn, rec=rec)
        if call is None:
            return self._fallback(st, rec, why)
        if kind == "failure":
            w = rules_action(st, rec, self.table["rules"])
            call["rules_would"] = {"kind": w.kind, "stage": w.stage, "why": w.why}
        else:
            call["rules_would"] = {"kind": "done", "stage": None, "why": "simulation ran"}
        st.awaiting = call
        return None

    def _fallback(self, st, rec, why, call=None, reply=None, err=None, applied=(), rejected=()):
        """The model could not decide: mixed takes the rules' action for a failure, llm leaves the run unchanged
        (a failed design ends with its failure), and a solve is kept in both."""
        self.fallbacks += 1
        st.awaiting = None
        decider = ("fallback: " + str(why))[:160]
        if rec.status == "failed" and self.mode == "mixed":
            action = rules_action(st, rec, self.table["rules"])
            self._log_llm(st, rec, call, reply, err, decider + " -> rules", list(applied), list(rejected), action=action)
            return self._apply_rules_action(st, rec, action)
        action = Action("stop" if rec.status == "failed" else "done", why="left unchanged: " + str(why))
        self._log_llm(st, rec, call, reply, err, decider, list(applied), list(rejected), action=action)
        return self._settle(st, rec)

    def _resolve_stage(self, call, reply, err):
        st, rec = call["st"], call["rec"]
        if st.awaiting is not call or self.ended:
            return
        st.awaiting = None
        raw, perr = (None, err) if reply is None else C.parse_reply(reply.text)
        if raw is None:
            return self._fallback(st, rec, perr or "no reply", call, reply, err)
        call["raw"] = raw
        kind = "failure" if rec.status == "failed" else "solve"
        valid, rejected = C.validate_actions(raw, {**self._view(st, kind), "fix_candidates": _fix_order(call)})
        applied = []
        for a in valid:
            bad = self._apply(st, rec, a)
            if bad is None:
                applied.append(a)
            else:
                rejected.append({"index": None, "action": a, "reasons": [bad]})
        if st.terminal or st.inflight:                              # this design has its answer
            return self._log_llm(st, rec, call, reply, err, "llm", applied, rejected)
        did = st.job.design_id
        if any(isinstance(r["action"], dict) and r["action"].get("design_id") == did for r in rejected):
            return self._fallback(st, rec, "an action on this design was not valid", call, reply, err, applied, rejected)
        # a valid reply with no action for this design: a solve stands, a failure ends the design
        why = "no action for this design: the solve stands" if kind == "solve" else \
            "no action for this design: it ends with its failure"
        self._log_llm(st, rec, call, reply, err, "llm", applied, rejected,
                      action=Action("done" if kind == "solve" else "stop", why=why))
        return self._settle(st, rec)

    def _resolve_start(self, call, reply, err):
        self.start_call = None
        if reply is None:
            parsed, note, bad = {}, err, True
        else:
            parsed, note = C.parse_start(reply.text, self.bounds)
            call["raw"] = parsed
            bad = not parsed and note is not None
        if bad:
            self.fallbacks += 1
        for s in parsed.values():
            s.pop("solver_threads", None)          # the value table's number stands
        self.defaults = parsed
        self.ready = True
        self._log_llm(None, None, call, reply, err, f"fallback: {note}" if bad else "llm",
                      [{"defaults": parsed}] if parsed else [], [{"note": note}] if note else [],
                      action=Action("defaults", why="first-launch settings"))

    def _resolve_idle(self, call, reply, err):
        self.idle_call = None
        if self.ended:
            return
        applied, rejected = [], []
        raw, perr = (None, err) if reply is None else C.parse_reply(reply.text)
        if raw is None:
            self.fallbacks += 1
            decider = f"fallback: {perr}"
        else:
            decider = "llm"
            call["raw"] = raw
            valid, rejected = C.validate_actions(raw, {**self._view(None, "idle"), "fix_candidates": _fix_order(call)})
            for a in valid:
                bad = self._apply(None, None, a)
                if bad is None:
                    applied.append(a)
                else:
                    rejected.append({"index": None, "action": a, "reasons": [bad]})
        self._log_llm(None, None, call, reply, err, decider, applied, rejected)
        if not applied and self._quiet():
            self._end("no_further_work")

    def _resolve_user(self, call, reply, err):
        """The model's answer to an operator message: its short reply goes to the terminal, its actions are applied."""
        self.user_call = None
        if self.ended:
            return
        applied, rejected = [], []
        raw, perr = (None, err) if reply is None else C.parse_reply(reply.text)
        if raw is None:
            self.fallbacks += 1
            decider = f"fallback: {perr}"
            self._event(f"LLM: could not act on your message ({perr})")
        else:
            decider = "llm"
            call["raw"] = raw
            valid, rejected = C.validate_actions(raw, {**self._view(None, "user"), "fix_candidates": _fix_order(call)})
            for a in valid:
                bad = self._apply(None, None, a)
                if bad is None:
                    applied.append(a)
                else:
                    rejected.append({"index": None, "action": a, "reasons": [bad]})
            msg = C.reply_message(reply.text)
            if msg:
                self._event(f"LLM -> you: {msg}")
        self._log_llm(None, None, call, reply, err, decider, applied, rejected)

    def _user_check(self):
        """Lines the operator typed in the terminal: each goes to the model at once, as a decision point of its own
        (messages that arrive while the model is answering wait and go together). Never refused for cost."""
        while True:
            try:
                text = str(self.user_feed.get_nowait()).strip()
            except queue.Empty:
                break
            if not text:
                continue
            if self.ended:
                self._event(f"you: {text}  (the campaign is already ending; not sent)")
                continue
            self._event(f"you: {text}")
            self.user_notes.append({"at_s": round(time.time() - self.t0), "text": text[:500]})
            self.user_pending.append(text[:500])
        if self.user_pending and self.user_call is None and self.started and not self.ended:
            new, self.user_pending = self.user_pending, []
            call, why = self._start_call("user", None, self._snapshot(None, None, "user", new=new), C.ReplyIn,
                                         force=True)
            if call is None:
                self._event(f"LLM: could not take your message ({why})")
            else:
                self.user_call = call

    def _gpu_slots(self):
        """How many design or setup launches may run at once: the GPU slots in the value table."""
        return max(1, int(self.table["capacity"].get("gpus", 1)))

    def _gpu_free(self):
        """Is a GPU slot free: fewer design and setup launches running or queued than slots."""
        busy = sum(1 for d in self.designs.values() if d.inflight in ("design", "setup"))
        return busy + len(self._planning()) < self._gpu_slots()

    # ---- idle trigger and the start call ----
    def _begin(self):
        """llm mode: one call for the first-launch settings before anything launches."""
        if self.ready or self.start_call is not None or self.ended:
            return
        snap = C.build_start_snapshot(
            brief=self.brief, limits=self.limits, budget=self._budget(), resources=self._resources(),
            defaults={k: v for k, v in self.settings.model_dump().items() if k in C.SettingsIn.model_fields},
            bounds=self.bounds, n_designs=len(self.designs), goal_k=self.goal["feasible_designs"])
        call, why = self._start_call("start", None, snap, C.StartIn)
        if call is None:
            self.fallbacks += 1
            self.ready = True
            self._log_llm(None, None, None, None, why, f"fallback: {why}", [], [],
                          action=Action("defaults", why="table values"))
        else:
            self.start_call = call

    def _quiet(self):
        """Nothing running, queued, being decided or being planned."""
        return (not self.pending and not self._planning()
                and all(d.inflight is None and d.awaiting is None for d in self.designs.values()))

    def _idle_groups(self):
        """["gpu"] when a local-model slot is free: fewer design and setup launches running, queued or being
        planned than slots. An idle CPU triggers nothing. Empty while any decision is open, since that decision
        may launch work."""
        n_gpu = len(self._planning())
        for st in self.designs.values():
            if st.awaiting is not None:
                return []
            n_gpu += st.inflight in ("design", "setup")
        if n_gpu < self._gpu_slots() and len(self.designs) + len(self._planning()) < self.cfg["max_designs"]:
            return ["gpu"]
        return []

    def _idle_check(self):
        """Fire a decision when a local-model slot is free, without waiting for the other launches."""
        if self.ended or not self.started or self.idle_call is not None:
            return
        quiet = self._quiet()
        if not self._budget_left():
            if quiet:
                self._end("compute_exhausted")
            return
        groups = self._idle_groups()
        if not groups:
            if quiet:
                self._end("no_further_work")
            return
        now = time.time()
        if not quiet and now - self.last_idle < self.cfg["idle_cooldown_s"]:
            return
        self.last_idle = now
        call, why = self._start_call("idle", None, self._snapshot(None, None, "idle", idle=groups), C.ReplyIn)
        if call is None:
            self.fallbacks += 1
            self._log_llm(None, None, None, None, why, f"fallback: {why}", [], [])
            if quiet:
                self._end("no_further_work")
            return
        self.idle_call = call

    # ---- applying actions ----
    def _apply(self, st, rec, a):
        """Do one validated action. Returns None, or the reason it could not be done. st and rec are the design
        and the stage record being decided (None for an idle decision)."""
        if not self.full_control and not self.user_notes and a.get("settings"):   # threads: only after you typed
            a["settings"].pop("solver_threads", None)
        kind, over = a["action"], (a.get("settings") or None)
        prio = _priority(a.get("priority"))
        if self.ended and kind not in ("keep", "cancel"):
            return "the campaign has ended"
        if kind == "stop":
            self._end("stopped_by_user")
            return None
        if kind == "keep":
            self._settle(st, rec)
            return None
        if kind == "cancel":
            self._discard(self.designs[a["design_id"]], a.get("why") or "cancelled by the controller")
            return None
        if kind == "rerun":
            stage = a["from_stage"]
            hint = C.compose_hint(self._rerun_hint(st, rec, stage), a.get("advice"))
            if not self.full_control and C.launch_signature(
                    st.job.design_id, stage, self._settings_for(st, stage, over).model_dump(), hint) in self.signatures:
                return "an identical launch was already made"
            self._rerun(st, rec, stage, hint, over, prio)
            return None
        if kind == "refine":
            t = self.designs[a["design_id"]]
            hint = C.compose_hint(None, a.get("advice"))
            eff = self._settings_for(t, "solve", over).max_nodes
            if not self.full_control and t.node_floor and eff is not None and eff <= t.node_floor:
                return (f"a solve of this design already failed on the mesh node limit at max_nodes {t.node_floor}: "
                        "raise max_nodes above that, or do not refine it")
            if not self.full_control and C.launch_signature(
                    t.job.design_id, "solve", self._settings_for(t, "solve", over).model_dump(), hint) in self.signatures:
                return "an identical solve was already made"
            if t.awaiting is not None:
                self._drop_call(t.awaiting)
                t.awaiting = None
            if t.terminal:
                t.terminal, t.result = False, None
            t.refines += 1
            t.refining = True
            self._queue(t, "solve", hint=hint, priority=prio, overrides=over)
            return None
        return self._variant(a, prio, over)

    def _rerun_hint(self, st, rec, stage):
        """The retry text: the same facts the rules use. The model's note is added by compose_hint."""
        if stage == "solve":                       # no model call: nothing to tell it
            return None
        if stage == "setup":
            return setup_hint(rec.error)
        if rec.stage == "design":
            script = read_script(rec.script_path)
            if rec.reason == "builder_length" or script is None:
                return length_hint()
            return design_hint(script, rec.error)
        script = read_script(st.design.script_path if st.design is not None else None)
        return retry_prompt(script, rec.error) if script is not None else None

    def _variant(self, a, prio, over):
        mode, pid = a["mode"], a.get("parent_id")
        if mode == "fresh" and self.variant_planner is not None and not pid:    # with pid: reuse its instructions
            return self._start_plan(a, prio, over)
        parent = self.designs.get(pid) if pid else None
        hint = None
        if mode == "from_parent":
            script = read_script(parent.best_solve.script_path)
            if script is None:
                return f"the script of parent {pid!r} is missing"
            metrics = (parent.best_solve.result or {}).get("metrics") or {}
            hint = C.variant_hint(mode, script, C.limit_report(metrics, self.limits, parent.best_solve.fidelity),
                                  a.get("advice"))
        else:
            hint = C.variant_hint(mode, None, None, a.get("advice"))
        base = (parent.job if parent is not None else self.template)
        return self._add_variant(a, base, prio, over, hint, pid if mode == "from_parent" else None)

    def _add_variant(self, a, base, prio, over, hint, parent_id, update=None):
        """Queue a new design copied from the job `base`, with a new id and seed. update: the planner's fields."""
        self.variant_n += 1                       # counts every variant, for its seed; the id has its own number
        source = None if update else base.design_id           # whose instructions the new design carries
        new_id = C.variant_id(set(self.designs), self.template.design_id, source)
        job = base.model_copy(update={**(update or {}), "design_id": new_id,
                                      "seed": (base.seed or 0) + 7919 * self.variant_n,
                                      "parent_ids": [parent_id] if parent_id else []})
        nd = DesignState(job=job, parent=parent_id)
        self.designs[new_id] = nd
        self._queue(nd, "design", hint=hint, priority=prio, overrides=over)
        what = ("a fix of " + parent_id if parent_id else
                "another try of " + source if source and a.get("parent_id") else "new variant")
        self._event(_parts(f"queued {new_id} for CAD creation ({what})",
                           ("LLM: " + a["why"]) if a.get("why") else ""))
        return None

    # ---- step 10: the planner writes fresh variants ----
    def _planning(self):
        return [c for c in self.calls if c["kind"] == "plan"]

    def _history(self):
        """What the planner reads about the designs so far."""
        out = []
        for did, st in self.designs.items():
            row = {"design": did, "intent": st.job.intent, "state": self._state(st)}
            if st.best_solve is not None:
                metrics = (st.best_solve.result or {}).get("metrics") or {}
                row["results"] = C.limit_lines(C.limit_report(metrics, self.limits, st.best_solve.fidelity))
            elif st.last_failure is not None:
                row["failed"] = f"{st.last_failure.stage}: {st.last_failure.reason}"
            if st.discarded:
                row["discarded"] = True
            out.append(row)
        return out

    def _start_plan(self, a, prio, over):
        cap = self.cfg["plan_failure_cap"]
        if self.plan_failures >= cap:
            return f"the planner failed {cap} times in a row: no more fresh variants"
        self.n_plans += 1
        call = {"id": self.n_plans, "kind": "plan", "st": None, "rec": None, "t0": time.time(), "dropped": False,
                "timeout": self.cfg["plan_timeout_s"], "action": a, "priority": prio, "over": over,
                "history": self._history()}
        call["future"] = self.pool.submit(self._plan_worker, call)
        self.calls.append(call)
        self._event(_parts("LLM: asked the planner for a new design", a.get("advice") or ""))
        return None

    def _plan_worker(self, call):
        """Runs on a pool thread. The cost carries the campaign's run_id, so it counts against its spending cap."""
        with ledger.tags(run_id=self.campaign_name, stage="planner"):
            return self.variant_planner(call["history"], call["action"].get("advice"))

    def _resolve_plan(self, call, item, err):
        if self.ended:
            return
        if item is None:
            self.plan_failures += 1
            self._both(f"no variant added: the planner gave no design ({err})")
            return
        self.plan_failures = 0
        if not self._budget_left():
            self._both("no variant added: the compute budget cannot afford another launch")
            return
        update = {"intent": item.intent, "prompt": item.prompt, "setup_prompt": item.setup_prompt,
                  "param_ranges": item.param_ranges}
        self._both(f"the planner's new design: {item.intent}")
        self._add_variant(call["action"], self.template, call["priority"], call["over"], None, None, update)

    def _discard(self, st, why):
        """cancel: a design that is running is cancelled before its next stage; one being decided or solved ends
        now. A solved design keeps its result on record, marked discarded: not ranked, refined or used as parent."""
        st.discarded = True
        if st.awaiting is not None:
            self._drop_call(st.awaiting)
            st.awaiting = None
        if st.inflight:
            st.cancelled = True
            if self.board is not None:
                self.board.cancel(st.job.design_id, why)
            return
        if st.terminal:
            st.disposition = "discarded"
            return
        self._settle(st)

    def _settle(self, st, rec=None, why=None):
        """Finish a design from what it has: its best solve, else a cancelled stage record, else its last
        failure, else a cancelled record."""
        if st.awaiting is not None:
            self._drop_call(st.awaiting)
            st.awaiting = None
        if st.best_solve is not None:
            base = ResultRecord.model_validate(st.best_solve.result)
        elif rec is not None and rec.status == "cancelled" and rec.result:
            base = ResultRecord.model_validate(rec.result)
        elif st.last_failure is not None:
            base = st.last_failure
        else:
            base = self._cancelled_result(st, why or self.end_reason or "ended")
        self._finish(st, base, "discarded" if st.discarded else None)

    # ---- the end of the campaign ----
    def _check_goal(self):
        """After every solve: do enough designs meet every limit? Then the campaign ends."""
        if self.ended:
            return True
        n = C.goal_count(self._rows(), self.limits, self.objectives, self.tbounds)
        if n >= self.goal["feasible_designs"]:
            self._end("requirements_met")
            return True
        return False

    def _end(self, why):
        """No new launches: pending launches are dropped, open decisions are dropped, designs that are not
        running are settled, and designs that are running finish their stage and settle in _advance."""
        if self.ended:
            return
        self.ended, self.end_reason = True, why
        self._both({"requirements_met": f"Campaign ends: {self.goal['feasible_designs']} designs meet every limit.",
                   "compute_exhausted": "Campaign ends: the compute budget is used up.",
                   "stopped_by_user": "Campaign ends: you asked the model to stop; running stages finish first.",
                   "no_further_work": "Campaign ends: every design is finished, the goal is not met, and the LLM "
                                      "has nothing more to try."}.get(why, f"Campaign ends: {why}."))
        for did, stage in self.pending_ids:
            d = self.designs[did]
            d.inflight = None
            d.launches[stage] -= 1
        self.pending, self.pending_ids = [], []
        for c in self.calls:
            c["dropped"] = True
        self.calls, self.idle_call, self.start_call, self.user_call = [], None, None, None
        for st in self.designs.values():
            st.awaiting = None
            if st.terminal:
                continue
            if st.inflight:
                st.cancelled = True
                if self.board is not None:
                    self.board.cancel(st.job.design_id, f"campaign ended: {why}")
            else:
                self._settle(st, why=why)


# ---------------- the workflows ----------------
_RUNS = {}          # campaign name -> {"board", "fns", "run_id"}: the blocks are module functions, not closures


class StageFailed(RuntimeError):
    """Raised inside a workflow whose stage failed, so AuCaM counts the workflow as failed."""


async def _run_stage(stage, reporter, ctx):
    run = _RUNS[ctx["campaign"]]
    did = ctx["design_id"]
    # a first report, so that a workflow that dies before its stage record still tells the controller whose it was
    await reporter.emit(score={"design_id": did, "stage": stage, "status": "running"})
    job = JobSpec.model_validate(ctx["job"])
    settings = RunSettings.model_validate(ctx["settings"])
    if f"{did}/{stage}/{ctx.get('launch_no', 1)}" in run["on_cpu"]:        # gpu_policy.launch_key
        settings = settings.model_copy(update={"solve_device": "cpu"})
    common = dict(hint=ctx.get("hint"), launch_no=ctx.get("launch_no", 1), cancel=run["board"].watcher(did),
                  run_id=run["run_id"])
    fn, wd = run["fns"][stage], ctx["workdir"]
    if stage == "design":
        def call():
            return fn(job, settings, wd, **common)
    elif stage == "setup":
        def call():
            return fn(job, settings, wd, ctx["try_dir"], **common)
    else:
        def call():
            return fn(job, settings, wd, ctx["try_dir"], ctx["choice"], setup_dir=ctx["setup_dir"],
                      view_path=ctx["view_path"], setup_warnings=ctx["setup_warnings"], **common)
    # AuCaM starts a launch when a slot and its resources are free: this is when one really begins
    n, wait = ctx.get("launch_no", 1), time.time() - ctx.get("requested_at", time.time())
    extra = ""
    if stage == "solve":
        extra = (f" ({settings.fidelity} fidelity, {settings.solver_threads} solver thread(s)"
                 + (", CalculiX on CPU" if settings.solve_device == "cpu" else "") + ")")
    run["event"](f"AuCaM: started {did} on {_sw(stage)}" + (f" (try {n})" if n > 1 else "") + extra
                 + (f", after {wait:.0f}s in the queue" if wait >= 1 else ""))
    rec = await asyncio.to_thread(call)
    # spend is reported once, after the stage returns (token spend is only known then)
    await reporter.emit(
        score={"design_id": did, "stage": stage, "status": rec.status, "reason": rec.reason,
               "record_path": rec.record_path},
        metrics={"local_tokens": rec.spend.local_tokens, "cpu_hours": rec.spend.cpu_core_s / 3600,
                 "gpu_hours": rec.spend.gpu_s / 3600})
    if rec.status == "failed":
        raise StageFailed(f"{stage} failed for {did}: {rec.reason}")


async def design_block(reporter: WorkflowReporter, context=None):
    await _run_stage("design", reporter, context)


async def setup_block(reporter: WorkflowReporter, context=None):
    await _run_stage("setup", reporter, context)


async def solve_block(reporter: WorkflowReporter, context=None):
    await _run_stage("solve", reporter, context)


BLOCKS = {"design": design_block, "setup": setup_block, "solve": solve_block}


LLM_MAX_RUNNING = 16      # per stage, when the LLM decides: only a guard against a runaway answer


def build_spec(controller, table, *, name, policy_interval_s=1.0, idle_exit_s=120.0, spending=None,
               summary_path=None):
    if controller.mode in LLM_MODES:
        longest = controller.cfg["decide_timeout_s"]
        if controller.variant_planner is not None:
            longest = max(longest, controller.cfg["plan_timeout_s"])
        need = longest + 2 * policy_interval_s
        if idle_exit_s <= need:
            raise ValueError(f"idle_exit_s {idle_exit_s} must be longer than the controller's decision timeout plus "
                             f"two polls ({need}), or AuCaM may end the campaign while a decision is open")
    par, claims, limits = table["parallel"], table["claims"], table["limits"]
    cpus = max(os.cpu_count() or 1, sum(par[s] * claims[s].get("cpus", 1) for s in STAGES))
    capacity = {"cpus": cpus, **table["capacity"]}
    if controller.full_control:                    # the LLM says what starts: AuCaM's caps are set out of its way,
                                                   # except gpus, which limits the local model (2 at once)
        controller.scheduler = policy = LLMStartPolicy(controller)
        par = {s: LLM_MAX_RUNNING for s in STAGES}
        capacity = {"cpus": 1000, "gpus": table["capacity"].get("gpus", 2)}
    else:
        policy = GpuUsagePolicy(controller)

    def wf(stage):
        return WorkflowConfig(name=stage, block=BLOCKS[stage], spending_limit=dict(limits[stage]),
                              resources=dict(claims[stage]), launch_on_start=False, learn=False,
                              max_running=par[stage])
    return CampaignSpec(
        name=name,
        budget=CampaignBudget(max_concurrent_workflows=sum(par[s] for s in STAGES),
                              max_concurrency_per_workflow=max(par[s] for s in STAGES), capacity=capacity,
                              spending={k: v for k, v in (spending or {}).items() if k in AUCAM_DIMS}),
        controller=controller, workflows=[wf(s) for s in STAGES],
        policy_interval_s=policy_interval_s, idle_exit_s=idle_exit_s,
        scheduling_policy=policy, summary_path=summary_path)


@dataclass
class CampaignRun:
    outcome: object                      # aucam.CampaignOutcome
    results: dict                        # design_id -> ResultRecord
    stages: dict                         # design_id -> [StageRecord]
    decisions: list                      # the controller's log
    controller: StageController = None
    dispositions: dict = field(default_factory=dict)   # design_id -> kept, failed, cancelled, discarded
    remaining: dict = field(default_factory=dict)      # spending limit minus what AuCaM charged, per dimension
    end_reason: str = ""                 # requirements_met, compute_exhausted, no_further_work, all_finished, or AuCaM's
    fallbacks: int = 0                   # decisions the controller could not make (llm and mixed)


def _read_stdin(feed):
    """Terminal lines into the queue the controller reads (a daemon thread: it ends with the process)."""
    try:
        for line in sys.stdin:
            if line.strip():
                feed.put(line.strip())
    except (OSError, ValueError):
        return


async def run_campaign(jobs, *, mode="rules", workdir="runs/step7", table=None, name=None, cm=None, board=None,
                       fns=None, policy_interval_s=1.0, idle_exit_s=120.0, spending=None, summary_path=None,
                       async_dir=None, echo=False, user_input=False, user_feed=None, variant_planner=None):
    """Run one execution campaign over `jobs` and return a CampaignRun.

    mode: "static", "rules", "llm" or "mixed" (the last two need `spending` and a cloud model for the controller
    role). table: value table (None, path or dict). board: a CancelBoard, to cancel designs from outside. fns:
    replace "design", "setup" and/or "solve" stage functions (tests). cm: reuse a CampaignManager, for several
    campaigns in one process (one at a time). spending: campaign limits per dimension, for example
    {"local_tokens": 500000, "gpu_hours": 2}. The ledger rows of the campaign carry run_id=name.
    async_dir: where radical.asyncflow puts its asyncflow.session.<id> folder; default <workdir>/asyncflow.
    echo: print the plain-language decision log live (it is always written to <workdir>/decisions.txt).
    user_input: llm and mixed only: read lines typed in the terminal and send each to the model at once. user_feed:
    a queue.Queue of such lines instead (tests). variant_planner: llm and mixed only: (history, advice) -> PlanItem
    for fresh variants (planner.variant_planner).
    """
    name = name or f"exec_{uuid.uuid4().hex[:6]}"
    table = load_table(table)
    board = board or CancelBoard()
    controller = StageController(jobs, mode=mode, table=table, workdir=workdir, board=board, name=name,
                                 spending=spending, echo=echo, user_feed=user_feed, variant_planner=variant_planner)
    _RUNS[name] = {"board": board, "run_id": name, "event": controller._event, "on_cpu": controller.on_cpu,
                   "fns": {"design": design_stage, "setup": setup_stage, "solve": solve_stage, **(fns or {})}}
    if user_input and mode in LLM_MODES:
        threading.Thread(target=_read_stdin, args=(controller.user_feed,), daemon=True).start()
        controller._event("you can type a message to the cloud model at any time (for example: stop) and press Enter")
    env_before = os.environ.get("MECH_LLM_LLM_CONTROL")
    os.environ["MECH_LLM_LLM_CONTROL"] = "1" if controller.full_control else "0"
    pid_file = controller.workdir / "campaign.pid"      # resource_monitor.py: which processes are this campaign's
    pid_file.write_text(str(os.getpid()))
    try:
        spec = build_spec(controller, table, name=name, policy_interval_s=policy_interval_s,
                          idle_exit_s=idle_exit_s, spending=spending, summary_path=summary_path)
        with asyncflow_dir(async_dir or controller.workdir / "asyncflow"):
            outcome = await (cm or CampaignManager(install_signal_handlers=False)).run(spec)
    finally:
        pid_file.unlink(missing_ok=True)
        _RUNS.pop(name, None)
        controller.shutdown()
        if env_before is None:
            os.environ.pop("MECH_LLM_LLM_CONTROL", None)
        else:
            os.environ["MECH_LLM_LLM_CONTROL"] = env_before
    controller._event(f"AuCaM: campaign over ({outcome.exit_reason}; spent {getattr(outcome, 'spent', None)}; "
                      f"cloud ${controller._spent()['usd']:.4f})")
    unfinished = not controller.all_terminal()
    if unfinished:
        controller.close_unfinished(outcome.exit_reason)
    why = str(outcome.exit_reason)
    if controller.end_reason:
        end = controller.end_reason
    elif unfinished and ("spend" in why.lower() or "budget" in why.lower()):
        end = "compute_exhausted"
    else:
        end = why if unfinished else "all_finished"
    spent = dict(getattr(outcome, "spent", None) or {})
    spent["usd"] = controller._spent()["usd"]
    return CampaignRun(outcome=outcome, results={d: s.result for d, s in controller.designs.items()},
                       stages={d: list(s.records) for d, s in controller.designs.items()},
                       decisions=list(controller.decisions), controller=controller,
                       dispositions={d: s.disposition for d, s in controller.designs.items()},
                       remaining={k: round(v - spent.get(k, 0), 6) for k, v in (spending or {}).items()},
                       end_reason=end, fallbacks=controller.fallbacks)


def run_campaign_sync(jobs, **kw):
    return asyncio.run(run_campaign(jobs, **kw))
