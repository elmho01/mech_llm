"""Runs a campaign on AuCaM: one `design`, `setup` or `solve` workflow per stage launch.

    run = run_campaign_sync(jobs, mode="rules")        # jobs: list of schemas.JobSpec
    run.results["ab12cd34"]                             # a schemas.ResultRecord
    run.stages["ab12cd34"]                              # the StageRecords of that design, oldest first
    run.decisions                                       # the controller's log: stage record in, action out

What lives where:
  campaign_controller.py  the controller: what to launch first, and what follows each finished stage
  campaign_log.py         the plain-language lines the controller writes to the terminal and decisions.txt
  gpu_policy.py           the scheduling policies: which queued launch AuCaM starts next
  stages.py               the three stage functions a workflow runs on a worker thread

Each workflow runs one stage attempt (stages.design_stage / setup_stage / solve_stage), reports a small summary
and the path of its stage record, and the controller reads that record to choose the next launch. Setup and
solve are separate workflows so the controller sees the face choice before any solve, and can act on a failed
solve without repeating the setup model call.

Spend. While a stage runs, its workflow reports its spend so far to AuCaM every REPORT_EVERY_S seconds:
local tokens, measured CPU time and GPU time (meter.py). AuCaM checks these running totals against the stage's
limits every policy cycle and cancels a launch past them; it charges the last report. Local tokens are reported
but not limited (no stage limit names them); live_view.py shows them with their electricity cost (local_cost.py). The claims in the value
table still decide what fits on the machine at once, but they are no longer what a launch is charged.

Ending. When a campaign ends (goal, budget, failure limit, the model, or "stop" typed), stages still running get
rounds.stop_grace_s seconds and are then stopped (stopper.py). Ctrl+C stops them at once.
"""
import asyncio
import contextlib
import functools
import json
import os
import pathlib
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field

from aucam import CampaignBudget, CampaignManager, CampaignSpec, WorkflowConfig, WorkflowReporter

from campaign_controller import MODES, CancelBoard, StageController
from campaign_log import stage_word
from gpu_policy import GpuUsagePolicy, LLMStartPolicy
import ledger
from meter import Meter
from mode_rules import load_mode
from schemas import JobSpec
from stage_schemas import RunSettings
from stages import design_stage, setup_stage, solve_stage
from value_table import STAGES, load_table

__all__ = ["MODES", "CampaignRun", "load_mode", "load_table", "run_campaign", "run_campaign_sync"]

LLM_MAX_RUNNING = 16      # per stage, when the model starts the launches: only a guard against a runaway answer
REPORT_EVERY_S = 2.0      # running spend goes to AuCaM this often (it checks it once per policy cycle anyway)
STAGE_FUNCTIONS = {"design": design_stage, "setup": setup_stage, "solve": solve_stage}


# ---------------- asyncflow's folder ----------------
@contextlib.contextmanager
def asyncflow_dir(path):
    """Keep radical.asyncflow's `asyncflow.session.<id>` folders under `path` instead of the current folder.

    AuCaM creates its WorkflowEngine without a work_dir, so asyncflow writes its session folder (task stdout and
    stderr, telemetry) into whatever folder the process was started from. While this is active,
    WorkflowEngine.create gets work_dir=path. The original is put back on exit; use it for one campaign at a time."""
    from radical.asyncflow import WorkflowEngine
    path = pathlib.Path(path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    original = WorkflowEngine.__dict__["create"]
    create_with_defaults = original.__func__

    async def create(cls, *args, **kw):
        kw.setdefault("work_dir", str(path))
        return await create_with_defaults(cls, *args, **kw)

    WorkflowEngine.create = classmethod(create)
    try:
        yield path
    finally:
        WorkflowEngine.create = original


# ---------------- the workflows ----------------
_RUNS = {}          # campaign name -> what its workflows need: the blocks are module functions, not closures


class StageFailed(RuntimeError):
    """Raised inside a workflow whose stage failed, so AuCaM counts the workflow as failed."""


def _extra_stage_args(stage, ctx):
    """What a stage function takes besides (job, settings, workdir): (positional args, keyword args)."""
    if stage == "design":
        return (), {}
    if stage == "setup":
        return (ctx["try_dir"],), {}
    return (ctx["try_dir"], ctx["choice"]), {"setup_dir": ctx["setup_dir"], "view_path": ctx["view_path"],
                                              "setup_warnings": ctx["setup_warnings"]}


def _start_text(stage, ctx, settings):
    """The event line for a launch that really begins now (AuCaM starts it when a slot and its resources are free)."""
    n = ctx.get("launch_no", 1)
    waited = time.time() - ctx.get("requested_at", time.time())
    detail = ""
    if stage == "solve":
        detail = (f" ({settings.fidelity} fidelity, {settings.solver_threads} solver thread(s)"
                  + (", CalculiX on CPU" if settings.solve_device == "cpu" else "") + ")")
    return (f"AuCaM: started {ctx['design_id']} on {stage_word(stage)}" + (f" (try {n})" if n > 1 else "") + detail
            + (f", after {waited:.0f}s in the queue" if waited >= 1 else ""))


def _spend_metrics(local_tokens, cpu_s, gpu_s):
    """Spend so far in AuCaM's dimensions. Running totals: each report replaces the one before."""
    return {"local_tokens": local_tokens, "cpu_hours": cpu_s / 3600, "gpu_hours": gpu_s / 3600}


async def _run_stage(stage, reporter, ctx):
    run = _RUNS[ctx["campaign"]]
    design_id, launch_no = ctx["design_id"], ctx.get("launch_no", 1)
    meter = Meter()
    run["meters"].add(meter)
    # a first report, so that a workflow that dies before its stage record still tells the controller whose it
    # was. It already carries spend (zero), so AuCaM checks this launch on what it reports from the start.
    running = {"design_id": design_id, "stage": stage, "status": "running"}
    await reporter.emit(score=running, metrics=_spend_metrics(**meter.totals()))

    job = JobSpec.model_validate(ctx["job"])
    settings = RunSettings.model_validate(ctx["settings"])
    if f"{design_id}/{stage}/{launch_no}" in run["on_cpu"]:        # gpu_policy.launch_key
        settings = settings.model_copy(update={"solve_device": "cpu"})
    args, kwargs = _extra_stage_args(stage, ctx)
    run["event"](_start_text(stage, ctx, settings))

    call = functools.partial(
        STAGE_FUNCTIONS[stage], job, settings, ctx["workdir"], *args, **kwargs, hint=ctx.get("hint"),
        launch_no=launch_no, cancel=run["board"].watcher(design_id), run_id=run["run_id"])
    stage_done = asyncio.ensure_future(asyncio.to_thread(run["switch"].run, meter.run, call))
    while True:                     # spend so far, every few seconds, until the stage returns
        done, _ = await asyncio.wait({stage_done}, timeout=REPORT_EVERY_S)
        if done:
            break
        await reporter.emit(score=running, metrics=_spend_metrics(**meter.totals()))
    rec = stage_done.result()
    run["meters"].discard(meter)

    # the final totals: the stage record's spend, summed from the same ledger rows the meter booked
    await reporter.emit(
        score={"design_id": design_id, "stage": stage, "status": rec.status, "reason": rec.reason,
               "record_path": rec.record_path},
        metrics=_spend_metrics(rec.spend.local_tokens, rec.spend.cpu_core_s, rec.spend.gpu_s))
    if rec.status == "failed":
        raise StageFailed(f"{stage} failed for {design_id}: {rec.reason}")


async def design_block(reporter: WorkflowReporter, context=None):
    await _run_stage("design", reporter, context)


async def setup_block(reporter: WorkflowReporter, context=None):
    await _run_stage("setup", reporter, context)


async def solve_block(reporter: WorkflowReporter, context=None):
    await _run_stage("solve", reporter, context)


BLOCKS = {"design": design_block, "setup": setup_block, "solve": solve_block}


# ---------------- the campaign spec ----------------
def _check_idle_exit(controller, idle_exit_s, policy_interval_s):
    """AuCaM ends a campaign that is idle for idle_exit_s: that must outlast any open model decision."""
    longest = controller.cfg["decide_timeout_s"]
    if controller.variant_planner is not None:
        longest = max(longest, controller.cfg["plan_timeout_s"])
    need = longest + 2 * policy_interval_s
    if idle_exit_s <= need:
        raise ValueError(f"idle_exit_s {idle_exit_s} must be longer than the controller's decision timeout plus "
                         f"two polls ({need}), or AuCaM may end the campaign while a decision is open")


def build_spec(controller, table, *, name, policy_interval_s=1.0, idle_exit_s=120.0, summary_path=None):
    """The AuCaM CampaignSpec: one workflow per stage, capped by the value table, with the scheduling policy."""
    rules = controller.rules
    if rules.cloud_controller:
        _check_idle_exit(controller, idle_exit_s, policy_interval_s)
    parallel, claims, limits = table["parallel"], table["claims"], table["limits"]
    cpus = max(os.cpu_count() or 1, sum(parallel[s] * claims[s].get("cpus", 1) for s in STAGES))
    capacity = {"cpus": cpus, **table["capacity"]}
    if rules.launch_scheduler == "llm":
        # the model says what starts: AuCaM's caps are set out of its way, except the gpus, which limit the
        # local model (2 at once)
        controller.scheduler = policy = LLMStartPolicy(controller)
        parallel = {s: LLM_MAX_RUNNING for s in STAGES}
        capacity = {"cpus": 1000, "gpus": table["capacity"].get("gpus", 2)}
    else:
        policy = GpuUsagePolicy(controller)

    workflows = [WorkflowConfig(name=s, block=BLOCKS[s], spending_limit=dict(limits[s]), resources=dict(claims[s]),
                                launch_on_start=False, learn=False, max_running=parallel[s]) for s in STAGES]
    budget = CampaignBudget(max_concurrent_workflows=sum(parallel[s] for s in STAGES),
                            max_concurrency_per_workflow=max(parallel[s] for s in STAGES), capacity=capacity,
                            spending=controller.costs.aucam_limits())
    return CampaignSpec(name=name, budget=budget, controller=controller, workflows=workflows,
                        policy_interval_s=policy_interval_s, idle_exit_s=idle_exit_s, scheduling_policy=policy,
                        summary_path=summary_path)


# ---------------- running a campaign ----------------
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
    fallbacks: int = 0                   # decisions the controller could not make (cloud controller only)


def _read_stdin(feed):
    """Terminal lines into the queue the controller reads (a daemon thread: it ends with the process)."""
    try:
        for line in sys.stdin:
            if line.strip():
                feed.put(line.strip())
    except (OSError, ValueError):
        return


@contextlib.contextmanager
def _llm_control_env(model_handles_gpu_solves):
    """MECH_LLM_LLM_CONTROL tells gpu_solver and sim_job who handles a GPU solve (gpu_solve_handling in the mode
    file): "1" the model (no memory wait, a failure goes to it), "0" code (wait, retry, CalculiX). Restored on exit."""
    before = os.environ.get("MECH_LLM_LLM_CONTROL")
    os.environ["MECH_LLM_LLM_CONTROL"] = "1" if model_handles_gpu_solves else "0"
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("MECH_LLM_LLM_CONTROL", None)
        else:
            os.environ["MECH_LLM_LLM_CONTROL"] = before


async def _watch_budget(controller, meters):
    """End the campaign when its spend, running work included, reaches a limit: the grace period starts then."""
    limits = {k: v for k, v in (controller.costs.limits or {}).items() if v}
    while limits and not controller.ended:
        await asyncio.sleep(REPORT_EVERY_S)
        spent = controller.costs.spent()
        for meter in list(meters):
            live = meter.live_totals()
            spent["cpu_hours"] += live["cpu_s"] / 3600
            spent["gpu_hours"] += live["gpu_s"] / 3600
        if any(spent.get(k, 0) >= v for k, v in limits.items()):
            controller._end("compute_exhausted")


async def _wait_for_stages(switch, grace_s):
    """AuCaM can end a campaign while stage threads still run: they get the grace period and are then stopped."""
    if switch.busy:
        switch.arm("the campaign is over", grace_s)
    deadline = time.time() + grace_s + 30
    while switch.busy and time.time() < deadline:
        await asyncio.sleep(0.5)


def _end_reason(controller, exit_reason, unfinished):
    """Why the campaign ended: the controller's own reason, else compute running out, else AuCaM's."""
    if controller.end_reason:
        return controller.end_reason
    why = str(exit_reason)
    if unfinished and ("spend" in why.lower() or "budget" in why.lower()):
        return "compute_exhausted"
    return why if unfinished else "all_finished"


async def run_campaign(jobs, *, mode="rules", workdir="runs/campaigns", table=None, name=None, policy_interval_s=1.0,
                       idle_exit_s=120.0, spending=None, summary_path=None, echo=False, user_input=False,
                       variant_planner=None, user_feed=None, round_info=None, first_hints=None):
    """Run one campaign over `jobs` and return a CampaignRun.

    mode: a mode name ("static", "rules", "mixed", "llm": the columns of settings/modes.csv) or a
          mode_rules.ModeRules. A mode with cloud_controller true needs `spending` and a cloud model.
    table: value table (None for value_table.json, a path, or a dict).
    spending: campaign limits per dimension, for example {"usd": 0.05, "cpu_hours": 1, "gpu_hours": 2}.
    echo: print the plain-language log live (it is always written to <workdir>/decisions.txt).
    user_input: lines typed in the terminal go to the cloud model at once (only if the mode's operator_messages).
    variant_planner: (history, advice) -> PlanItem for fresh variants (planner.variant_planner); used only when
          the cloud controller asks for a fresh variant.
    user_feed: a queue of typed lines that a session reads for all its rounds; used instead of user_input.
    round_info, first_hints: a session's round (campaign_controller.StageController).
    """
    name = name or f"campaign_{uuid.uuid4().hex[:6]}"
    table = load_table(table)
    board = CancelBoard()
    controller = StageController(jobs, mode=mode, table=table, workdir=workdir, board=board, name=name,
                                 spending=spending, echo=echo, variant_planner=variant_planner,
                                 round_info=round_info, first_hints=first_hints)
    meters, switch = set(), controller.switch
    grace_s = table["rounds"]["stop_grace_s"]
    _RUNS[name] = {"board": board, "run_id": name, "event": controller._event, "on_cpu": controller.on_cpu,
                   "switch": switch, "meters": meters}
    if user_input or user_feed is not None:
        if user_feed is not None:
            controller.user_feed = user_feed
        else:
            threading.Thread(target=_read_stdin, args=(controller.user_feed,), daemon=True).start()
        also = ", or any other message to the cloud model," if controller.rules.operator_messages else ""
        controller._event(f"you can type stop (or q){also} at any time and press Enter")

    with _llm_control_env(controller.rules.gpu_solve_handling == "llm"):
        pid_file = controller.workdir / "campaign.pid"      # resource_monitor.py: which processes are this campaign's
        pid_file.write_text(str(os.getpid()))
        # live_view.py: which ledger rows are this run's, and the limits the budget row is drawn against
        # (kept after the run; spending is empty in a mode without a budget)
        (controller.workdir / "run.json").write_text(json.dumps({"run_id": name,
                                                                 "ledger": str(ledger.path().resolve()),
                                                                 "spending": controller.costs.limits}))
        watch = asyncio.ensure_future(_watch_budget(controller, meters))
        try:
            spec = build_spec(controller, table, name=name, policy_interval_s=policy_interval_s,
                              idle_exit_s=idle_exit_s, summary_path=summary_path)
            with asyncflow_dir(controller.workdir / "asyncflow"):
                outcome = await CampaignManager(install_signal_handlers=False).run(spec)
        except BaseException:                       # Ctrl+C or a crash: nothing is waited for
            switch.stop_now("interrupted")
            raise
        finally:
            watch.cancel()
            await _wait_for_stages(switch, grace_s)
            switch.stop_now()                       # whatever is left, such as a dropped planner call
            pid_file.unlink(missing_ok=True)
            _RUNS.pop(name, None)
            controller.shutdown()

    cloud_usd = controller.costs.spent()["usd"]
    controller._event(f"AuCaM: campaign over ({outcome.exit_reason}; spent {getattr(outcome, 'spent', None)}; "
                      f"cloud ${cloud_usd:.4f})")
    unfinished = not controller.all_terminal()
    if unfinished:
        controller.close_unfinished(outcome.exit_reason)
    spent = dict(getattr(outcome, "spent", None) or {})
    spent["usd"] = cloud_usd
    designs = controller.designs
    return CampaignRun(outcome=outcome, results={d: s.result for d, s in designs.items()},
                       stages={d: list(s.records) for d, s in designs.items()},
                       decisions=list(controller.decisions), controller=controller,
                       dispositions={d: s.disposition for d, s in designs.items()},
                       remaining=controller.costs.remaining(spent),
                       end_reason=_end_reason(controller, outcome.exit_reason, unfinished),
                       fallbacks=controller.fallbacks)


def run_campaign_sync(jobs, **kw):
    return asyncio.run(run_campaign(jobs, **kw))
