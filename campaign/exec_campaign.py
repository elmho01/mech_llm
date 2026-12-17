"""What runs on AuCaM: one `design`, `setup` or `solve` workflow per stage launch, one `local_call` or `cloud_call`
workflow per model call (calls.py), and the CampaignSpec that holds them. live_campaign.py runs the campaign: one
for a whole session, the rounds in it one after another.

    run = run_campaign_sync(jobs, mode="rules")        # one campaign of one round; jobs: list of schemas.JobSpec
    run.results["ab12cd34"]                             # a schemas.ResultRecord
    run.stages["ab12cd34"]                              # the StageRecords of that design, oldest first
    run.decisions                                       # the controller's log: stage record in, action out

What lives where:
  live_campaign.py        the AuCaM campaign and its controller, which hands each poll to the running round
  campaign_controller.py  a round's controller: what to launch first, and what follows each finished stage
  campaign_log.py         the plain-language lines the controller writes to the terminal and decisions.txt
  gpu_policy.py           the scheduling policies: which queued launch AuCaM starts next
  launch.py               the three stage functions a workflow runs on a worker thread
  ledger.py               AuCaM's results as a table, one row per stage

Each workflow runs one stage attempt (stages.design_stage / setup_stage / solve_stage), reports a small summary
and the path of its stage record, and the controller reads that record to choose the next launch. Setup and
solve are separate workflows so the controller sees the face choice before any solve, and can act on a failed
solve without repeating the setup model call.

Spend. AuCaM is the only budget tracker and keeps the only ledger: every limit, cloud dollars and tokens included,
is in the campaign's spending, and everything spent is reported by the workflow that spent it (meter.py). A stage
workflow reports its CPU time and the GPU time of a GPU solve; a call workflow reports its tokens, dollars and the
model's GPU time. Both report every REPORT_EVERY_S seconds while they run. AuCaM checks the running totals against
each workflow's limits and the campaign's, and charges the last report. Local tokens are reported but not limited
unless --spending names them; live_view.py shows them with their electricity cost (local_cost.py).

GPU claims. Stages claim no GPU; local_call workflows do. (A stage holding a GPU while it waits for its own model call
would leave no slot for the call.) The limit on design and setup launches at once is the scheduling policy's.

Ending. When a round ends (goal, budget, failure limit, the model, or "stop" typed), stages still running get
rounds.stop_grace_s seconds and are then stopped (stopper.py). The same grace is AuCaM's cancel_grace_s, so work
that finishes in that time is kept when AuCaM itself cancels on a spent budget. Ctrl+C stops at once.
"""
import asyncio
import contextlib
import functools
import os
import pathlib
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field

from aucam import CampaignBudget, CampaignDecision, CampaignSpec, WorkflowConfig, WorkflowReporter

from campaign import calls
from core import runner
from core import runlog
from stages import sim_job
from controller.campaign_controller import MODES, StageController
from controller.campaign_log import stage_word
from core.meter import Meter
from controller.mode_rules import load_mode
from core.schemas import JobSpec
from stages.stage_schemas import RunSettings
from stages.launch import design_stage, setup_stage, solve_stage
from core.value_table import STAGES, cpu_threads, load_table

__all__ = ["MODES", "CampaignRun", "load_mode", "load_table", "run_campaign_sync"]

LLM_MAX_RUNNING = 16      # AuCaM's cap per stage: only a guard; the scheduling policy keeps the table's parallel.<stage>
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
# what the workflows need: the blocks are module functions, not closures
_RUNS = {}          # round name (the context of a stage launch) -> the round's board, switch, broker, ...
_BROKERS = {}       # campaign name (the context of a model call) -> its calls.Broker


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
        detail = f" ({settings.fidelity} fidelity, {settings.solver_threads} solver thread(s))"
    return (f"AuCaM: started {ctx['design_id']} on {stage_word(stage)}" + (f" (try {n})" if n > 1 else "") + detail
            + (f", after {waited:.0f}s in the queue" if waited >= 1 else ""))


def _spend_metrics(totals):
    """A meter's totals in AuCaM's dimensions. Running totals: each report replaces the one before."""
    return {"local_tokens": totals["local_tokens"], "cloud_tokens": totals["cloud_tokens"], "usd": totals["usd"],
            "cpu_hours": totals["cpu_s"] / 3600, "gpu_hours": totals["gpu_s"] / 3600,
            "input_tokens": totals["input_tokens"], "output_tokens": totals["output_tokens"]}  # for the ledger


def _cancel_why(meter, limits):
    """Why AuCaM cancelled a running launch: the limit it ran past, else the campaign's."""
    used = _spend_metrics(meter.totals())
    past = [f"{k} {used[k]:.4g} used, limit {v:.4g}" for k, v in limits.items() if v and used.get(k, 0) > v]
    if past:
        return f"AuCaM cancelled it: past its spending limit ({'; '.join(past)})"
    return "AuCaM cancelled it: the campaign's budget ran out or it is ending"


async def _run_stage(stage, reporter, ctx):
    run = _RUNS[ctx["campaign"]]
    design_id, launch_no = ctx["design_id"], ctx.get("launch_no", 1)
    key = f"{design_id}/{stage}/{launch_no}"                    # gpu_policy.launch_key
    meter, broker = Meter(), run["broker"]
    switch = run["switch"].child()                              # AuCaM cancelling this launch stops it alone
    # a first report, so that a workflow that dies before its stage record still tells the controller whose it
    # was. It already carries spend (zero), so AuCaM checks this launch on what it reports from the start.
    row = [run["round"], stage, design_id, launch_no]           # its ledger row
    running = {"design_id": design_id, "stage": stage, "status": "running", "row": row}
    await reporter.emit(score=running, metrics=_spend_metrics(meter.totals()))

    job = JobSpec.model_validate(ctx["job"])
    settings = RunSettings.model_validate(ctx["settings"])
    if key in run["on_cpu"]:
        settings = settings.model_copy(update={"solve_device": "cpu"})
    args, kwargs = _extra_stage_args(stage, ctx)
    # the threads this launch claimed: its subprocesses are told to use no more (runner.py)
    runner.THREADS.set(settings.solver_threads if stage == "solve" else run["claims"][stage].get("cpus", 1))
    run["event"](_start_text(stage, ctx, settings))
    devices = []                                                # of a solve: where it really ran (sim_job.py)

    def on_device(text):
        devices.append("GPU" if "GPU" in text else "CPU")
        run["event"](f"AuCaM: {design_id} {stage_word(stage)} solving {text}")

    sim_job.ON_DEVICE.set(on_device)

    call = functools.partial(
        STAGE_FUNCTIONS[stage], job, settings, ctx["workdir"], *args, **kwargs, hint=ctx.get("hint"),
        launch_no=launch_no, cancel=run["board"].watcher(design_id), run_id=run["run_id"])
    ids = {"round": run["round"], "design_id": design_id, "stage": stage, "launch_no": launch_no}
    runlog.write("launch", **ids, settings=settings.model_dump(mode="json"), hint=ctx.get("hint"), args=args,
                 kwargs=kwargs)
    call = functools.partial(runlog.run_about, ids, call)     # the stage's own lines and model calls carry these
    broker.stage_started(key, run["limits"][stage].get("gpu_hours"), tuple(row))
    why, told = "AuCaM cancelled it", False
    try:
        stage_done = asyncio.ensure_future(asyncio.to_thread(switch.run, meter.run, calls.run_in, broker, key, call))
        reported = time.monotonic()
        while True:                     # until the stage returns: spend so far, and AuCaM's cancel
            done, _ = await asyncio.wait({stage_done}, timeout=calls.POLL_S)
            if done:
                break
            if time.monotonic() - reported >= REPORT_EVERY_S:
                reported = time.monotonic()
                await reporter.emit(score=running, metrics=_spend_metrics(meter.totals()))
            if await reporter.poll() == CampaignDecision.CANCEL:    # it has the grace period to finish
                if not told:
                    told, why = True, _cancel_why(meter, calls.stage_limits(stage, run["limits"][stage]))
                    run["event"](f"AuCaM: cancelling {design_id} {stage_word(stage)}. {why}. It has "
                                 f"{run['grace_s']:g}s to finish")
                switch.arm(why, run["grace_s"])
                broker.refuse(key, why)
        rec = stage_done.result()
        runlog.write("stage_result", **ids, status=rec.status, reason=rec.reason, error=rec.error,
                     signals=rec.signals, warnings=rec.warnings, record_path=rec.record_path, devices=devices)
    except asyncio.CancelledError:      # the grace period is over: kill what it still runs
        switch.stop_now(why)
        raise
    finally:
        broker.stage_ended(key)

    # the stage's own spend (its meter). The record's spend also holds its model calls, which AuCaM charged to them
    await reporter.emit(
        score={"design_id": design_id, "stage": stage, "status": rec.status, "reason": rec.reason,
               "record_path": rec.record_path, "row": row, "ran_on": devices[-1] if devices else ""},
        metrics=_spend_metrics(meter.totals()))
    if rec.status == "failed":
        raise StageFailed(f"{stage} failed for {design_id}: {rec.reason}")


async def _run_call(reporter, ctx):
    """One model call: all that a local_call or cloud_call workflow does."""
    broker = _BROKERS[ctx["campaign"]]
    req = broker.start(ctx["call_id"])
    if req is None:                     # nothing waits for it any more
        await reporter.emit(score={"call": ctx["call_id"], "status": "dropped"},
                            metrics=_spend_metrics(Meter().totals()))
        return
    score = {"call": req.id, "role": req.role, "status": "running", "row": req.row}
    call_done = None
    why = "AuCaM cancelled the model call"
    try:
        await reporter.emit(score=score, metrics=_spend_metrics(req.meter.totals()))
        call_done = asyncio.ensure_future(asyncio.to_thread(req.run))
        reported = time.monotonic()
        while not (await asyncio.wait({call_done}, timeout=calls.POLL_S))[0]:
            if req.abandoned.is_set():                  # a local call's connection is closed
                req.switch.stop_now("nothing waits for this call any more")
            if time.monotonic() - reported >= REPORT_EVERY_S:
                reported = time.monotonic()
                await reporter.emit(score=score, metrics=_spend_metrics(req.meter.totals()))
            if await reporter.poll() == CampaignDecision.CANCEL:
                limit = req.limit.get("gpu_hours")
                if limit and req.meter.totals()["gpu_s"] / 3600 > limit:    # past its own limit: cut now
                    req.switch.stop_now("the model call ran past the GPU-hour limit")
                # else the campaign is ending: the call has the grace period to answer
        await reporter.emit(score={**score, "status": "done"}, metrics=_spend_metrics(req.meter.totals()))
    finally:
        if call_done is None or not call_done.done():
            req.switch.stop_now(why)
            broker.finish(req, why)
        else:
            broker.finish(req)


async def design_block(reporter: WorkflowReporter, context=None):
    await _run_stage("design", reporter, context)


async def setup_block(reporter: WorkflowReporter, context=None):
    await _run_stage("setup", reporter, context)


async def solve_block(reporter: WorkflowReporter, context=None):
    await _run_stage("solve", reporter, context)


async def local_call_block(reporter: WorkflowReporter, context=None):
    await _run_call(reporter, context)


async def cloud_call_block(reporter: WorkflowReporter, context=None):
    await _run_call(reporter, context)


BLOCKS = {"design": design_block, "setup": setup_block, "solve": solve_block}
CALL_BLOCKS = {calls.LOCAL_CALL: local_call_block, calls.CLOUD_CALL: cloud_call_block}


# ---------------- the campaign spec ----------------
def build_spec(controller, table, *, name, rules, spending, policy, policy_interval_s=1.0, summary_path=None):
    """The AuCaM CampaignSpec of a session: one workflow per stage, capped by the value table, with the scheduling
    policy, and the two model-call workflows. spending: the session's limits, which AuCaM enforces. idle_exit_s is
    None: between rounds the campaign waits, for as long as you think about a question."""
    claims = {s: calls.stage_claims(table["claims"][s]) for s in STAGES}
    limits = {s: calls.stage_limits(s, table["limits"][s]) for s in STAGES}
    grace_s = table["rounds"]["stop_grace_s"]
    # the local model answers capacity.gpus calls at once; cloud calls are only waits on the network
    call_caps = {calls.LOCAL_CALL: max(1, int(table["capacity"].get("gpus", 2))),
                 calls.CLOUD_CALL: calls.CLOUD_CALLS_AT_ONCE}
    # all CPU work shares capacity.cpus threads: AuCaM starts a launch only when the threads it claims are free.
    # Cloud calls only wait on the network; their slivers are added on top.
    cpus = cpu_threads(table) + call_caps[calls.CLOUD_CALL] * calls.CLOUD_CPUS
    if rules.launch_scheduler == "llm":
        # the model says what starts: AuCaM's caps are set out of its way, except the gpus, which limit the
        # local model (2 calls at once)
        capacity = {"cpus": cpus, "gpus": table["capacity"].get("gpus", 2)}
    else:
        capacity = {**table["capacity"], "cpus": cpus}

    workflows = [WorkflowConfig(name=s, block=BLOCKS[s], spending_limit=limits[s], resources=claims[s],
                                launch_on_start=False, learn=False, max_running=LLM_MAX_RUNNING) for s in STAGES]
    workflows += [WorkflowConfig(name=t, block=CALL_BLOCKS[t], spending_limit=dict(calls.LIMITS[t]),
                                 resources=dict(calls.RESOURCES[t]), launch_on_start=False, learn=False,
                                 max_running=call_caps[t]) for t in call_caps]
    # target_utilization None: AuCaM must not lower how many workflows may run when the machine is busy, or a
    # stage could be left waiting on a call that has no slot
    budget = CampaignBudget(max_concurrent_workflows=len(STAGES) * LLM_MAX_RUNNING + sum(call_caps.values()),
                            max_concurrency_per_workflow=max(LLM_MAX_RUNNING, *call_caps.values()),
                            capacity=capacity, spending=dict(spending), target_utilization=None)
    return CampaignSpec(name=name, budget=budget, controller=controller, workflows=workflows,
                        policy_interval_s=policy_interval_s, idle_exit_s=None, scheduling_policy=policy,
                        summary_path=summary_path, cancel_grace_s=grace_s, shutdown_timeout_s=grace_s + 60)


# ---------------- running a campaign ----------------
@dataclass
class CampaignRun:
    """What one round did."""
    outcome: object                      # aucam.CampaignOutcome; None while the session's campaign goes on
    results: dict                        # design_id -> ResultRecord
    stages: dict                         # design_id -> [StageRecord]
    decisions: list                      # the controller's log
    controller: StageController = None
    dispositions: dict = field(default_factory=dict)   # design_id -> kept, failed, cancelled, discarded
    remaining: dict = field(default_factory=dict)      # the round's limits minus what AuCaM charged it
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
    file): "1" the model (no memory wait, a failure goes to it), "0" code (wait, retry, CPU). Restored on exit."""
    before = os.environ.get("MECH_LLM_LLM_CONTROL")
    os.environ["MECH_LLM_LLM_CONTROL"] = "1" if model_handles_gpu_solves else "0"
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("MECH_LLM_LLM_CONTROL", None)
        else:
            os.environ["MECH_LLM_LLM_CONTROL"] = before


def _end_reason(controller, exit_reason, unfinished):
    """Why the campaign ended: the controller's own reason, else compute running out, else AuCaM's."""
    if controller.end_reason:
        return controller.end_reason
    if controller.starved:
        return "compute_exhausted"
    why = str(exit_reason)
    if unfinished and ("spend" in why.lower() or "budget" in why.lower()):
        return "compute_exhausted"
    return why if unfinished else "all_finished"


def run_campaign_sync(jobs, *, mode="rules", workdir="runs/campaigns", table=None, name=None, policy_interval_s=1.0,
                      spending=None, summary_path=None, echo=False, user_input=False, variant_planner=None,
                      user_feed=None, first_hints=None):
    """One campaign with a single round over `jobs`; returns its CampaignRun. A session of several rounds is
    session.run_session.

    mode: a mode name ("static", "rules", "mixed", "llm": the columns of settings/modes.csv) or a
          mode_rules.ModeRules. A mode with cloud_controller true needs `spending` and a cloud model.
    table: value table (None for value_table.json, a path, or a dict).
    spending: campaign limits per dimension, for example {"usd": 0.05, "cpu_hours": 1, "gpu_hours": 2}.
    echo: print the plain-language log live (it is always written to <workdir>/decisions.txt).
    user_input: lines typed in the terminal go to the cloud model at once (only if the mode's operator_messages).
    variant_planner: (history, advice) -> PlanItem for fresh variants (planner.variant_planner); used only when
          the cloud controller asks for a fresh variant.
    user_feed: a queue of typed lines; used instead of user_input.
    """
    from campaign import live_campaign  # it builds on this module

    name = name or f"campaign_{uuid.uuid4().hex[:6]}"
    table = load_table(table)
    if user_input and user_feed is None:
        user_feed = queue.Queue()
        threading.Thread(target=_read_stdin, args=(user_feed,), daemon=True).start()
    campaign = live_campaign.LiveCampaign(name=name, workdir=workdir, table=table, mode=mode, spending=spending,
                                          policy_interval_s=policy_interval_s, summary_path=summary_path)
    run = campaign.run(lambda c: c.run_round(
        jobs, workdir=workdir, name=name, spending=spending, echo=echo, user_feed=user_feed,
        variant_planner=variant_planner, first_hints=first_hints))
    run.outcome = campaign.outcome
    return run
