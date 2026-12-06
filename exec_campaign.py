"""Step 7: an AuCaM execution campaign made of `design`, `setup` and `solve` stage workflows.

    run = run_campaign_sync(jobs, mode="rules")        # jobs: list of schemas.JobSpec
    run.results["ab12cd34"]                             # a schemas.ResultRecord, same shape as pipeline.run_job's
    run.stages["ab12cd34"]                              # the StageRecords of that design, oldest first
    run.decisions                                       # the controller's log: stage record in, action out

Flow. The controller launches one `design` workflow per job. Each stage workflow runs one attempt on a worker
thread (stages.design_stage / setup_stage / solve_stage) and reports a small summary plus the path of its stage
record. On completion the controller reads the stage record and chooses the next launch:

  design success  -> `setup` (HIGH priority, so finished designs move on first)
  setup success   -> `solve` (HIGH priority), unless the agent chose faces that already failed on this design
  solve success   -> the design is done
  any failure     -> static mode: the design ends with that failure.
                     rules mode: rerun with a hint, or stop (see rules_action).

Setup and solve are separate workflows so that the controller sees the face choice before any solve and can act
on a failed solve without repeating the setup model call.

`run_job` (pipeline.py) is not used: it stays outside as the whole-job baseline.

Controller modes: "static" (launch only: fixed settings, no rerun, no cancel) and "rules" (the same, plus reruns
with a hint inside a rerun cap, and stops on repeated failure). "llm" and "mixed" are step 14 and raise
NotImplementedError. Every decision is logged with the snapshot it was made from, to <workdir>/decisions.jsonl.

Cancel is between stages only, as in run_job: CancelBoard.cancel(design_id) or CancelBoard.stop() makes the next
stage of that design return a cancelled record before it starts any work. A stage already running is not
interrupted (a thread, a subprocess or a model call cannot be stopped from asyncio).

Everything the controller chooses per launch comes from value_table.json (or the dict you pass as `table`).
"""
import asyncio, contextlib, copy, json, os, pathlib, threading, time, uuid
from dataclasses import dataclass, field

from aucam import (CampaignBudget, CampaignController, CampaignManager, CampaignSpec, FIFOSchedulingPolicy,
                   LaunchPriority, LaunchRequest, PolicyResult, WorkflowConfig, WorkflowReporter)
from pipeline import PREVIOUS, retry_prompt
from schemas import JobSpec, ResultRecord
from stage_schemas import RunSettings, StageRecord
from stages import (design_hint, design_stage, finalize_result, length_hint, setup_hint, setup_stage, solve_stage)

TABLE_PATH = pathlib.Path(__file__).parent / "value_table.json"
MODES = ("static", "rules")
STAGES = ("design", "setup", "solve")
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
    """The value table: None for value_table.json, a path, or a dict (copied). Checks the run settings."""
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
    kind: str                  # next, rerun, stop, done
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


class StageController(CampaignController):
    """Launches the stages of every design and decides what follows each stage. See the module docstring."""

    def __init__(self, jobs, *, mode="rules", table=None, workdir="runs/step7", board=None, name="exec"):
        super().__init__(launch=[])
        if mode in ("llm", "mixed"):
            raise NotImplementedError("the LLM and mixed controller modes are step 14")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        if len({j.design_id for j in jobs}) != len(jobs):
            raise ValueError("two jobs have the same design_id")
        self.mode, self.campaign_name, self.board = mode, name, board
        self.table = load_table(table)
        self.settings = RunSettings.model_validate(self.table["settings"])
        self.workdir = pathlib.Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.designs = {j.design_id: DesignState(job=j) for j in jobs}
        self.pending: list[LaunchRequest] = []
        self.decisions: list[dict] = []
        self.started = False
        self.lost = 0

    # ---- launching ----
    def _settings_for(self, st, stage):
        if self.mode != "rules" or not st.reruns or stage == "solve":
            return self.settings
        step = self.table["rerun"]
        if stage == "setup":
            t = self.settings.setup_temperature + step["setup_temperature_step"] * st.reruns
            return self.settings.model_copy(update={"setup_temperature": round(min(t, 1.0), 3)})
        t = self.settings.design_temperature + step["design_temperature_step"] * st.reruns
        return self.settings.model_copy(update={"design_temperature": round(min(t, 1.0), 3)})

    def _request(self, st, stage, hint=None, priority=LaunchPriority.NORMAL):
        st.launches[stage] += 1
        ctx = {"campaign": self.campaign_name, "design_id": st.job.design_id, "stage": stage,
               "job": st.job.model_dump(mode="json"), "settings": self._settings_for(st, stage).model_dump(),
               "hint": hint, "workdir": str(self.workdir), "launch_no": st.launches[stage],
               "try_dir": st.design.try_dir if stage != "design" and st.design else None}
        if stage == "solve":
            s = st.setup
            ctx.update(choice=s.choice, setup_dir=s.setup_dir, view_path=s.view_path, setup_warnings=s.warnings)
        return LaunchRequest.make(stage, priority, context=ctx, requester=f"controller.{self.mode}",
                                  spending_limit=dict(self.table["limits"][stage]),
                                  resources=dict(self.table["claims"][stage]))

    def decide(self, obs):
        result = PolicyResult()
        if not self.started:
            self.started = True
            result.launch_requests += [self._request(st, "design") for st in self.designs.values()]
        result.launch_requests += self.pending
        self.pending = []
        result.terminate = self.is_goal_reached()
        return result

    def is_goal_reached(self):
        return all(st.terminal for st in self.designs.values())

    # ---- results ----
    def on_complete(self, result):
        super().on_complete(result)
        score = result.final_score if isinstance(result.final_score, dict) else {}
        st = self.designs.get(score.get("design_id"))
        if st is None:
            self.lost += 1
            return
        if score.get("status") == "running" or not score.get("record_path"):
            # the workflow ended without its stage record: it crashed, or AuCaM cancelled it
            stage = RESULT_STAGE.get(score.get("stage"), "design")
            self._finish(st, ResultRecord(
                design_id=st.job.design_id, round=st.job.round, status="failed", stage=stage,
                reason="workflow_error",
                error=f"the {score.get('stage')} workflow ended without a stage record (returncode {result.returncode})"))
            return
        try:
            rec = StageRecord.model_validate_json(pathlib.Path(score["record_path"]).read_text())
        except (OSError, ValueError) as e:
            self._finish(st, ResultRecord(
                design_id=st.job.design_id, round=st.job.round, status="failed",
                stage=RESULT_STAGE.get(score.get("stage"), "design"),
                reason="workflow_error", error=f"stage record unreadable: {e!r}"[:1500]))
            return
        self._advance(st, rec)

    def _advance(self, st, rec):
        st.records.append(rec)
        st.local_tokens += rec.spend.local_tokens
        if rec.status == "cancelled":
            self._log(st, rec, Action("done", why="cancelled"))
            return self._finish(st, ResultRecord.model_validate(rec.result))
        if rec.status == "success" and rec.stage == "solve":
            self._log(st, rec, Action("done", why="simulation ran"))
            return self._finish(st, ResultRecord.model_validate(rec.result))
        if rec.status == "success" and rec.stage == "setup":         # faces accepted by the code check
            if rec.choice in st.failed_choices:
                self._log(st, rec, Action("stop", why="repeated_choice: the rerun chose faces that already failed "
                                                      "to solve on this design"))
                return self._finish(st, st.last_failure)
            st.setup = rec
            self._log(st, rec, Action("next", "solve", why="setup succeeded"))
            self.pending.append(self._request(st, "solve", priority=LaunchPriority.HIGH))
            return None
        if rec.status == "success":                                  # a valid design
            if rec.script_sha in st.failed_shas:
                self._log(st, rec, Action("stop", why="repeated_design: the rerun made the same script again"))
                return self._finish(st, st.last_failure)
            st.design, st.setup, st.failed_choices = rec, None, []
            self._log(st, rec, Action("next", "setup", why="design succeeded"))
            self.pending.append(self._request(st, "setup", priority=LaunchPriority.HIGH))
            return None
        self._failure(st, rec)

    def _failure(self, st, rec):
        st.last_failure = ResultRecord.model_validate(rec.result)
        action = self.decide_action(st, rec)
        self._log(st, rec, action)
        if rec.stage == "solve" and rec.choice is not None:
            st.failed_choices.append(rec.choice)
        if action.kind != "rerun":
            return self._finish(st, st.last_failure)
        st.reruns += 1
        if action.stage == "design":
            sha = rec.script_sha if rec.stage == "design" else (st.design.script_sha if st.design else None)
            if sha:
                st.failed_shas.add(sha)
            st.design = st.setup = None
        elif action.stage == "setup":
            st.setup = None
        self.pending.append(self._request(st, action.stage, hint=action.hint))
        return None

    def decide_action(self, st, rec) -> Action:
        """After a failed stage. Step 14 replaces or shares this with an LLM call."""
        if self.mode == "static":
            return Action("stop", why="static mode: no reruns")
        return rules_action(st, rec, self.table["rules"])

    def _finish(self, st, base):
        st.result = finalize_result(st.job, base, st.records)
        st.terminal = True
        d = self.workdir / st.job.design_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(st.result.model_dump_json(indent=2))

    def close_unfinished(self, why):
        """Designs still open when the campaign ended (spending limit, idle, stop): a cancelled record each,
        naming the stage that did not run."""
        for st in self.designs.values():
            if not st.terminal:
                stage = "design" if st.design is None else ("setup" if st.setup is None else "simulate")
                self._finish(st, ResultRecord(
                    design_id=st.job.design_id, round=st.job.round, status="cancelled", stage=stage,
                    reason=f"campaign_{why}", resume_at=PREVIOUS[stage],
                    error=f"the campaign ended ({why}) before {stage}"))

    def _log(self, st, rec, action):
        row = {"ts": round(time.time(), 3), "mode": self.mode, "design_id": st.job.design_id,
               "after": {"stage": rec.stage, "status": rec.status, "reason": rec.reason, "launch_no": rec.launch_no},
               "snapshot": {"reruns": st.reruns, "launches": dict(st.launches), "local_tokens": st.local_tokens,
                            "seconds": rec.seconds, "fidelity": rec.fidelity, "signals": rec.signals,
                            "warnings": rec.warnings[:5], "spend": rec.spend.model_dump(),
                            "error": (rec.error or "")[:300] or None},
               "action": {"kind": action.kind, "stage": action.stage, "hint": action.hint is not None,
                          "why": action.why}}
        self.decisions.append(row)
        with open(self.workdir / "decisions.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    def get_summary(self):
        return {"mode": self.mode, "decisions": len(self.decisions), "unmatched_completions": self.lost,
                "designs": {did: {"status": st.result.status if st.result else None,
                                  "reason": st.result.reason if st.result else None,
                                  "launches": dict(st.launches), "reruns": st.reruns}
                            for did, st in self.designs.items()}}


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


def build_spec(controller, table, *, name, policy_interval_s=1.0, idle_exit_s=120.0, spending=None,
               summary_path=None):
    par, claims, limits = table["parallel"], table["claims"], table["limits"]
    cpus = max(os.cpu_count() or 1, sum(par[s] * claims[s].get("cpus", 1) for s in STAGES))
    capacity = {"cpus": cpus, **table["capacity"]}

    def wf(stage):
        return WorkflowConfig(name=stage, block=BLOCKS[stage], spending_limit=dict(limits[stage]),
                              resources=dict(claims[stage]), launch_on_start=False, learn=False,
                              max_running=par[stage])
    return CampaignSpec(
        name=name,
        budget=CampaignBudget(max_concurrent_workflows=sum(par[s] for s in STAGES),
                              max_concurrency_per_workflow=max(par[s] for s in STAGES), capacity=capacity,
                              spending=dict(spending or {})),
        controller=controller, workflows=[wf(s) for s in STAGES],
        policy_interval_s=policy_interval_s, idle_exit_s=idle_exit_s,
        scheduling_policy=FIFOSchedulingPolicy(), summary_path=summary_path)


@dataclass
class CampaignRun:
    outcome: object                      # aucam.CampaignOutcome
    results: dict                        # design_id -> ResultRecord
    stages: dict                         # design_id -> [StageRecord]
    decisions: list                      # the controller's log
    controller: StageController = None


async def run_campaign(jobs, *, mode="rules", workdir="runs/step7", table=None, name=None, cm=None, board=None,
                       fns=None, policy_interval_s=1.0, idle_exit_s=120.0, spending=None, summary_path=None,
                       async_dir=None):
    """Run one execution campaign over `jobs` and return a CampaignRun.

    mode: "static" or "rules". table: value table (None, path or dict). board: a CancelBoard, to cancel designs
    from outside. fns: replace "design", "setup" and/or "solve" stage functions (tests). cm: reuse a
    CampaignManager, for several campaigns in one process (one at a time). spending: campaign limits per
    dimension, for example {"local_tokens": 500000}. The ledger rows of the campaign carry run_id=name.
    async_dir: where radical.asyncflow puts its asyncflow.session.<id> folder; default <workdir>/asyncflow.
    """
    name = name or f"exec_{uuid.uuid4().hex[:6]}"
    table = load_table(table)
    board = board or CancelBoard()
    controller = StageController(jobs, mode=mode, table=table, workdir=workdir, board=board, name=name)
    _RUNS[name] = {"board": board, "run_id": name,
                   "fns": {"design": design_stage, "setup": setup_stage, "solve": solve_stage, **(fns or {})}}
    spec = build_spec(controller, table, name=name, policy_interval_s=policy_interval_s,
                      idle_exit_s=idle_exit_s, spending=spending, summary_path=summary_path)
    try:
        with asyncflow_dir(async_dir or controller.workdir / "asyncflow"):
            outcome = await (cm or CampaignManager(install_signal_handlers=False)).run(spec)
    finally:
        _RUNS.pop(name, None)
    if not controller.is_goal_reached():
        controller.close_unfinished(outcome.exit_reason)
    return CampaignRun(outcome=outcome, results={d: s.result for d, s in controller.designs.items()},
                       stages={d: list(s.records) for d, s in controller.designs.items()},
                       decisions=list(controller.decisions), controller=controller)


def run_campaign_sync(jobs, **kw):
    return asyncio.run(run_campaign(jobs, **kw))
