"""What runs on AuCaM: one `design`, `setup` or `solve` workflow per stage launch, one `local_call` or `cloud_call`
workflow per model call (calls.py), and the CampaignSpec that holds them. live_campaign.py runs it: every round is its
own campaign.

A stage workflow runs one stage function (stages/launch.py) on a worker thread, reports a small summary with the path of
its stage record, and the controller reads that record to choose the next launch.

Spend. AuCaM is the only budget tracker: every limit is in the round's spending, and a workflow reports what it spent
(meter.py): dollars and tokens, and the GPU time of a local call nobody asked for. A launch's CPU and GPU hours are what
it claimed times its run time. Every workflow reports every REPORT_EVERY_S seconds while it runs (_watch); that
heartbeat is also what stale_timeout_s follows. Local tokens are reported but not limited unless --spending names them.

GPU claims. Design and setup claim one GPU each, so two of them run at once at most; a local model call a stage asks for
claims none more, and a local call nobody asked for (the controller's, the scheduler's) claims one.

Stopping. AuCaM's CANCEL (a design the model cancelled, a launch past its limit, a spent budget) ends a workflow at
once (cancel_grace_s is AuCaM's default, 0). Its processes are AsyncFlow tasks (flow_bridge.py), so they are killed with
it, and its switch (processes.py) cuts off what its thread waits on. When the controller ends a round it fires the round's
switch, and every stage reports that it was stopped.
"""
import asyncio
import contextlib
import functools
import pathlib
import time
from dataclasses import dataclass, field

from aucam import CampaignBudget, CampaignSpec, WorkflowConfig, WorkflowReporter

from campaign import calls
from campaign.flow_bridge import FlowBridge
from core import processes
from core import runlog
from controller.base import StageController
from controller.campaign_log import stage_word
from core.meter import Meter
from core.schemas import JobSpec, RunSettings
from stages.launch import design_stage, setup_stage, solve_stage
from core.value_table import STAGES, cpu_threads, local_model_limit

LLM_MAX_RUNNING = 16      # AuCaM's cap per stage when the model schedules: only a guard (otherwise parallel.<stage>)
REPORT_EVERY_S = 2.0      # running spend goes to AuCaM this often: the heartbeat of every workflow
STALE_TIMEOUT_S = 30.0    # AuCaM cancels a workflow that reported nothing for this long
EVERY_WORKFLOW = dict(launch_on_start=False, learn=False, stale_timeout_s=STALE_TIMEOUT_S)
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


# ---------------- one round's entry in the tables the workflows read ----------------
def register_round(name, controller, round_no):
    """Make a round's controller visible to its workflows (AuCaM calls the blocks with only a context)."""
    _BROKERS[name] = controller.broker
    _RUNS[name] = {"run_id": name, "event": controller.log.event, "switch": controller.switch,
                   "broker": controller.broker, "limits": controller.table["limits"],
                   "claims": controller.table["claims"], "round": round_no,
                   "cancel_reason": controller.cancel_reason}


def unregister_round(name):
    _RUNS.pop(name, None)
    _BROKERS.pop(name, None)


# ---------------- the workflows ----------------
# what the workflows need: the blocks are module functions, not closures
_RUNS = {}          # round name (the context of a stage launch) -> its switch, broker, event line, cancel_reason, ...
_BROKERS = {}       # round name (the context of a model call) -> its calls.Broker


class StageFailed(RuntimeError):
    """Raised inside a workflow whose stage failed, so AuCaM counts the workflow as failed."""


def _extra_stage_args(stage, ctx):
    """What a stage function takes besides (job, settings, workdir): (positional args, keyword args)."""
    if stage == "design":
        return (), {}
    if stage == "setup":
        again = ("choice", "view_path", "setup_warnings")       # only when the same faces are meshed again
        return (ctx["try_dir"],), ({k: ctx[k] for k in again} if ctx.get("choice") else {})
    return (ctx["try_dir"], ctx["choice"]), {"setup_dir": ctx["setup_dir"], "view_path": ctx["view_path"],
                                              "setup_warnings": ctx["setup_warnings"]}


def _start_text(stage, ctx, settings):
    """The event line for a launch that really begins now (AuCaM starts it when a slot and its resources are free)."""
    n = ctx.get("launch_no", 1)
    waited = time.time() - ctx.get("requested_at", time.time())
    detail = ""
    if stage == "solve":
        level = "" if settings.model_checks_setup else f"{settings.fidelity} fidelity, "
        detail = f" ({level}{settings.solver_threads} solver thread(s))"
    elif stage == "setup" and ctx.get("choice"):
        detail = " (same faces, another mesh)"
    return (f"AuCaM: started {ctx['design_id']} on {stage_word(stage)}" + (f" (try {n})" if n > 1 else "") + detail
            + (f", after {waited:.0f}s in the queue" if waited >= 1 else ""))


def _spend_metrics(totals, gpu=False):
    """A meter's totals in AuCaM's dimensions. Running totals: each report replaces the one before. CPU and GPU
    hours are left out, so AuCaM charges what the launch claimed times its run time (a stage's GPU is the local
    model's, which its own calls use). gpu: report the model's measured GPU time (a local call nobody asked for)."""
    out = {k: totals[k] for k in ("local_tokens", "cloud_tokens", "usd", "input_tokens", "output_tokens")}
    return {**out, "gpu_hours": totals["gpu_s"] / 3600} if gpu else out


async def _watch(task, reporter, score, meter, each=None, gpu=False):
    """Until `task` is done: report the spend every REPORT_EVERY_S (the heartbeat stale_timeout_s follows) and run
    `each` every poll."""
    last = time.monotonic()
    while not (await asyncio.wait({task}, timeout=calls.POLL_S))[0]:
        if each:
            each()
        if time.monotonic() - last >= REPORT_EVERY_S:
            last = time.monotonic()
            await reporter.emit(score=score, metrics=_spend_metrics(meter.totals(), gpu))


async def _run_stage(stage, reporter, ctx, flow):
    run = _RUNS[ctx["campaign"]]
    design_id, launch_no = ctx["design_id"], ctx.get("launch_no", 1)
    key = f"{design_id}/{stage}/{launch_no}"                    # llm_mode.launch_key
    meter, broker = Meter(), run["broker"]
    switch = run["switch"].child()                              # AuCaM cancelling this launch stops it alone
    row = [run["round"], stage, design_id, launch_no]           # its ledger row
    # a first report, so that a workflow that dies before its stage record still tells the controller whose it was
    running = {"design_id": design_id, "stage": stage, "status": "running", "row": row}
    await reporter.emit(score=running, metrics=_spend_metrics(meter.totals()))

    job = JobSpec.model_validate(ctx["job"])
    settings = RunSettings.model_validate(ctx["settings"])
    args, kwargs = _extra_stage_args(stage, ctx)
    # the threads this launch claimed: its subprocesses are told to use no more (processes.py)
    processes.THREADS.set(settings.solver_threads if stage == "solve" else run["claims"][stage].get("cpus", 1))
    run["event"](_start_text(stage, ctx, settings))

    call = functools.partial(
        STAGE_FUNCTIONS[stage], job, settings, ctx["workdir"], *args, **kwargs, hint=ctx.get("hint"),
        launch_no=launch_no, cancel=lambda: run["cancel_reason"](design_id), run_id=run["run_id"])
    ids = {"round": run["round"], "design_id": design_id, "stage": stage, "launch_no": launch_no}
    runlog.write("launch", **ids, settings=settings.model_dump(mode="json"), hint=ctx.get("hint"), args=args,
                 kwargs=kwargs)
    call = functools.partial(runlog.run_about, ids, call)     # the stage's own lines and model calls carry these
    if flow is not None:                                      # its subprocesses are flow tasks of this workflow
        call = functools.partial(processes.with_flow, FlowBridge(flow, asyncio.get_running_loop()).run, call)
    broker.stage_started(key, tuple(row))
    try:
        stage_done = asyncio.ensure_future(asyncio.to_thread(switch.run, meter.run, calls.run_in, broker, key, call))
        await _watch(stage_done, reporter, running, meter)
        rec = stage_done.result()
        runlog.write("stage_result", **ids, status=rec.status, reason=rec.reason, error=rec.error,
                     signals=rec.signals, warnings=rec.warnings, record_path=rec.record_path)
    except asyncio.CancelledError:      # AuCaM cancelled this launch
        run["event"](f"AuCaM: cancelled {design_id} {stage_word(stage)}")
        broker.refuse(key, "AuCaM cancelled it")
        switch.stop_now("AuCaM cancelled it")
        raise
    finally:
        broker.stage_ended(key)

    # the stage's own spend (its meter). The record's spend also holds its model calls, which AuCaM charged to them
    await reporter.emit(
        score={"design_id": design_id, "stage": stage, "status": rec.status, "reason": rec.reason,
               "record_path": rec.record_path, "row": row},
        metrics=_spend_metrics(meter.totals()))
    if rec.status == "failed":
        raise StageFailed(f"{stage} failed for {design_id}: {rec.reason}")


async def _run_call(reporter, ctx):
    """One model call: all that a local_call or cloud_call workflow does."""
    broker = _BROKERS[ctx["campaign"]]
    req = broker.start(ctx["call_id"])
    if req is None:                     # nothing waits for it any more
        await reporter.emit(score={"call": ctx["call_id"], "status": "dropped"}, metrics=_spend_metrics(Meter().totals()))
        return
    score = {"call": req.id, "role": req.role, "status": "running", "row": req.row}
    gpu = "gpus" in req.resources       # only a call that claims a GPU reports the time it used
    call_done, why = None, "AuCaM cancelled the model call"

    def abandoned():                    # a local call's connection is closed
        if req.abandoned.is_set():
            req.switch.stop_now("nothing waits for this call any more")

    try:
        await reporter.emit(score=score, metrics=_spend_metrics(req.meter.totals(), gpu))
        call_done = asyncio.ensure_future(asyncio.to_thread(req.run))
        await _watch(call_done, reporter, score, req.meter, each=abandoned, gpu=gpu)
        await reporter.emit(score={**score, "status": "done"}, metrics=_spend_metrics(req.meter.totals(), gpu))
    finally:
        if call_done is None or not call_done.done():
            req.switch.stop_now(why)
            broker.finish(req, why)
        else:
            broker.finish(req)


async def design_block(reporter: WorkflowReporter, context=None, flow=None):
    await _run_stage("design", reporter, context, flow)


async def setup_block(reporter: WorkflowReporter, context=None, flow=None):
    await _run_stage("setup", reporter, context, flow)


async def solve_block(reporter: WorkflowReporter, context=None, flow=None):
    await _run_stage("solve", reporter, context, flow)


async def local_call_block(reporter: WorkflowReporter, context=None):
    await _run_call(reporter, context)


async def cloud_call_block(reporter: WorkflowReporter, context=None):
    await _run_call(reporter, context)


BLOCKS = {"design": design_block, "setup": setup_block, "solve": solve_block}
CALL_BLOCKS = {calls.LOCAL_CALL: local_call_block, calls.CLOUD_CALL: cloud_call_block}


# ---------------- the campaign spec ----------------
def build_spec(controller, *, name, spending, policy_interval_s=1.0, summary_path=None):
    """The AuCaM CampaignSpec of one round: a workflow type per stage and per kind of model call.
    spending: the round's limits, which AuCaM enforces. idle_exit_s is None: a round waits for a model's answer."""
    table = controller.table
    # where the model says what starts, the table's caps are out of its way
    caps = {s: LLM_MAX_RUNNING if controller.model_starts_launches else table["parallel"][s] for s in STAGES}
    # model calls at once: the local model's, which the GPUs limit (a call no stage asked for claims one), and the
    # cloud's, which only wait on the network
    caps[calls.LOCAL_CALL], caps[calls.CLOUD_CALL] = 2 * local_model_limit(table), calls.CLOUD_CALLS_AT_ONCE
    # all CPU work shares capacity.cpus threads. The slivers of CPU the calls claim are added on top
    cpus = cpu_threads(table) + (caps[calls.LOCAL_CALL] + caps[calls.CLOUD_CALL]) * calls.CPU_SLIVER
    flows = [WorkflowConfig(name=s, block=BLOCKS[s], spending_limit=dict(table["limits"][s]),
                            resources=dict(table["claims"][s]), max_running=caps[s], **EVERY_WORKFLOW) for s in STAGES]
    flows += [WorkflowConfig(name=t, block=CALL_BLOCKS[t], spending_limit=dict(calls.LIMITS[t]),
                             resources={"cpus": calls.CPU_SLIVER}, max_running=caps[t], **EVERY_WORKFLOW)
              for t in CALL_BLOCKS]
    # target_utilization None: AuCaM must not lower how many workflows may run when the machine is busy, or a
    # stage could be left waiting on a call that has no slot
    budget = CampaignBudget(max_concurrent_workflows=sum(caps.values()), max_concurrency_per_workflow=max(caps.values()),
                            capacity={**table["capacity"], "cpus": cpus}, spending=dict(spending),
                            target_utilization=None)
    return CampaignSpec(name=name, budget=budget, controller=controller, workflows=flows,
                        policy_interval_s=policy_interval_s, idle_exit_s=None, scheduling_policy=controller.start_policy(),
                        summary_path=summary_path, shutdown_timeout_s=60)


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


def _end_reason(controller, exit_reason, unfinished):
    """Why the campaign ended: the controller's own reason, else compute running out, else AuCaM's."""
    if controller.end_reason:
        return controller.end_reason
    why = str(exit_reason)
    if unfinished and ("spend" in why.lower() or "budget" in why.lower()):
        return "compute_exhausted"
    return why if unfinished else "all_finished"
