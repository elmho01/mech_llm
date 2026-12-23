"""What runs on AuCaM: one `design`, `setup` or `solve` workflow per stage launch, one `local_call` or `cloud_call`
workflow per model call (calls.py), and the CampaignSpec that holds them. live_campaign.py runs it: every round is
its own campaign, built from the settings as they are when the round starts.

    run = run_campaign_sync(jobs, mode="rules")        # one campaign of one round; jobs: list of schemas.JobSpec
    run.results["ab12cd34"]                             # a schemas.ResultRecord
    run.stages["ab12cd34"]                              # the StageRecords of that design, oldest first
    run.decisions                                       # the controller's log: stage record in, action out

What lives where:
  live_campaign.py        runs the round's campaign, then collects what it did (CampaignRun)
  campaign_controller.py  a round's controller: what to launch first, and what follows each finished stage
  campaign_log.py         the plain-language lines the controller writes to the terminal and decisions.txt
  start_policy.py         the scheduling policy of the mode llm: which queued launch AuCaM starts next
  launch.py               the three stage functions a workflow runs on a worker thread
  ledger.py               AuCaM's results as a table, one row per stage

Each workflow runs one stage attempt (stages.design_stage / setup_stage / solve_stage), reports a small summary
and the path of its stage record, and the controller reads that record to choose the next launch. Setup and
solve are separate workflows so the controller sees the face choice before any solve, and can act on a failed
solve without repeating the setup model call.

Spend. AuCaM is the only budget tracker: every limit is in the round's spending, and a workflow reports what it
spent (meter.py): dollars and tokens, and the GPU time of a local call nobody asked for. A launch's CPU and GPU hours
are what it claimed times its run time (AuCaM's own), not measured. Every workflow reports every REPORT_EVERY_S
seconds while it runs (_watch); that heartbeat is also what stale_timeout_s follows, and it goes on while the
workflow is paused. Local tokens are reported but not limited unless --spending names them; live_view.py shows them
with their electricity cost (local_cost.py).

GPU claims. Design and setup claim one GPU each (table claims), so two of them run at once at most; a local model
call a stage asks for claims none more, and a local call nobody asked for (the controller's, the scheduler's)
claims one, which waits when both are taken.

Pause and cancel. Every workflow supports AuCaM's PAUSE and RESUME (_signal: the controller sends them while the
session is paused). On CANCEL a launch has rounds.stop_grace_s seconds to finish, except a design the controller
discarded: nothing wants its result, so it is stopped at once (campaign_controller._stage_signals).

Subprocesses. A stage's CAD, mesh and solve processes are AsyncFlow tasks of its workflow (flow_bridge.py), so
cancelling the stage stops the process and everything it started.

Ending. When a round ends (goal, budget, the model, or "stop" typed), stages still running get
rounds.stop_grace_s seconds and are then stopped (stopper.py). The same grace is AuCaM's cancel_grace_s, so work
that finishes in that time is kept when AuCaM itself cancels on a spent budget. Ctrl+C stops at once.
"""
import asyncio
import contextlib
import functools
import pathlib
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field

from aucam import CampaignBudget, CampaignDecision, CampaignSpec, WorkflowConfig, WorkflowReporter

from campaign import calls
from campaign.flow_bridge import FlowBridge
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
from core.value_table import STAGES, cpu_threads, load_table, local_model_limit

__all__ = ["MODES", "CampaignRun", "load_mode", "load_table", "run_campaign_sync"]

LLM_MAX_RUNNING = 16      # AuCaM's cap per stage when the model schedules: only a guard (otherwise parallel.<stage>)
REPORT_EVERY_S = 2.0      # running spend goes to AuCaM this often: the heartbeat of every workflow
STALE_TIMEOUT_S = 30.0    # AuCaM cancels a workflow that reported nothing for this long (a pause keeps beating)
# every workflow type: AuCaM pauses and resumes it (_signal), never times a pause out, and cancels a silent one
EVERY_WORKFLOW = dict(launch_on_start=False, learn=False, supports_pause=True, pause_timeout_s=None,
                      stale_timeout_s=STALE_TIMEOUT_S)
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
def register_round(name, controller, table, round_no):
    """Make a round's controller visible to its workflows (AuCaM calls the blocks with only a context)."""
    _BROKERS[name] = controller.broker
    _RUNS[name] = {"run_id": name, "event": controller._event, "switch": controller.switch, "broker": controller.broker,
                   "limits": table["limits"], "grace_s": table["rounds"]["stop_grace_s"], "claims": table["claims"],
                   "round": round_no, "cancel_reason": controller.cancel_reason}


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
        return (ctx["try_dir"],), ({"choice": ctx["choice"]} if ctx.get("choice") else {})
    return (ctx["try_dir"], ctx["choice"]), {"setup_dir": ctx["setup_dir"], "view_path": ctx["view_path"],
                                              "setup_warnings": ctx["setup_warnings"]}


def _start_text(stage, ctx, settings):
    """The event line for a launch that really begins now (AuCaM starts it when a slot and its resources are free)."""
    n = ctx.get("launch_no", 1)
    waited = time.time() - ctx.get("requested_at", time.time())
    detail = ""
    if stage == "solve":
        level = "" if settings.setup_prepares else f"{settings.fidelity} fidelity, "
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


async def _signal(reporter, task, beat):
    """AuCaM's pending signal for this workflow (None: none). A PAUSE is held here until RESUME, CANCEL or the end
    of `task`, and the heartbeat goes on meanwhile, so that a paused workflow is not taken for a stale one."""
    signal = await reporter.poll()
    paused = signal == CampaignDecision.PAUSE
    while paused:
        await beat()
        await asyncio.sleep(calls.POLL_S)
        signal = await reporter.poll()
        paused = signal is None and not task.done()      # RESUME or CANCEL ends the pause
    return None if signal == CampaignDecision.RESUME else signal


async def _watch(task, reporter, score, meter, on_cancel, each=None, gpu=False):
    """Until `task` is done: report the spend every REPORT_EVERY_S (the heartbeat stale_timeout_s follows), hold a
    PAUSE (_signal), run `each` every poll, and call on_cancel() when AuCaM sends CANCEL."""
    async def beat():
        await reporter.emit(score=score, metrics=_spend_metrics(meter.totals(), gpu))

    last = time.monotonic()
    while not (await asyncio.wait({task}, timeout=calls.POLL_S))[0]:
        if each:
            each()
        if time.monotonic() - last >= REPORT_EVERY_S:
            last = time.monotonic()
            await beat()
        if await _signal(reporter, task, beat) == CampaignDecision.CANCEL:     # it has the grace period to finish
            on_cancel()


async def _run_stage(stage, reporter, ctx, flow):
    run = _RUNS[ctx["campaign"]]
    design_id, launch_no = ctx["design_id"], ctx.get("launch_no", 1)
    key = f"{design_id}/{stage}/{launch_no}"                    # start_policy.launch_key
    meter, broker = Meter(), run["broker"]
    switch = run["switch"].child()                              # AuCaM cancelling this launch stops it alone
    row = [run["round"], stage, design_id, launch_no]           # its ledger row
    # a first report, so that a workflow that dies before its stage record still tells the controller whose it was
    running = {"design_id": design_id, "stage": stage, "status": "running", "row": row}
    await reporter.emit(score=running, metrics=_spend_metrics(meter.totals()))

    job = JobSpec.model_validate(ctx["job"])
    settings = RunSettings.model_validate(ctx["settings"])
    args, kwargs = _extra_stage_args(stage, ctx)
    # the threads this launch claimed: its subprocesses are told to use no more (runner.py)
    runner.THREADS.set(settings.solver_threads if stage == "solve" else run["claims"][stage].get("cpus", 1))
    run["event"](_start_text(stage, ctx, settings))
    sim_job.ON_DEVICE.set(lambda text: run["event"](f"AuCaM: {design_id} {stage_word(stage)} solving {text}"))

    call = functools.partial(
        STAGE_FUNCTIONS[stage], job, settings, ctx["workdir"], *args, **kwargs, hint=ctx.get("hint"),
        launch_no=launch_no, cancel=lambda: run["cancel_reason"](design_id), run_id=run["run_id"])
    ids = {"round": run["round"], "design_id": design_id, "stage": stage, "launch_no": launch_no}
    runlog.write("launch", **ids, settings=settings.model_dump(mode="json"), hint=ctx.get("hint"), args=args,
                 kwargs=kwargs)
    call = functools.partial(runlog.run_about, ids, call)     # the stage's own lines and model calls carry these
    if flow is not None:                                      # its subprocesses are flow tasks of this workflow
        call = functools.partial(runner.with_flow, FlowBridge(flow, asyncio.get_running_loop()).run, call)
    broker.stage_started(key, tuple(row))
    why = "AuCaM cancelled it"

    def cancelled():
        discarded = run["cancel_reason"](design_id) == "cancel requested"       # nothing wants its result: stop now
        run["event"](f"AuCaM: cancelling {design_id} {stage_word(stage)}"
                     + ("" if discarded else f". It has {run['grace_s']:g}s to finish"))
        switch.arm(why, 0 if discarded else run["grace_s"])
        broker.refuse(key, why)

    try:
        stage_done = asyncio.ensure_future(asyncio.to_thread(switch.run, meter.run, calls.run_in, broker, key, call))
        await _watch(stage_done, reporter, running, meter, cancelled)
        rec = stage_done.result()
        runlog.write("stage_result", **ids, status=rec.status, reason=rec.reason, error=rec.error,
                     signals=rec.signals, warnings=rec.warnings, record_path=rec.record_path)
    except asyncio.CancelledError:      # the grace period is over: kill what it still runs
        switch.stop_now(why)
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

    def cancelled():
        limit = req.limit.get("gpu_hours")
        if limit and req.meter.totals()["gpu_s"] / 3600 > limit:    # past its own limit: cut now
            req.switch.stop_now("the model call ran past the GPU-hour limit")
        # else the campaign is ending: the call has the grace period to answer

    def abandoned():                    # a local call's connection is closed
        if req.abandoned.is_set():
            req.switch.stop_now("nothing waits for this call any more")

    try:
        await reporter.emit(score=score, metrics=_spend_metrics(req.meter.totals(), gpu))
        call_done = asyncio.ensure_future(asyncio.to_thread(req.run))
        await _watch(call_done, reporter, score, req.meter, cancelled, each=abandoned, gpu=gpu)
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
def build_spec(controller, table, *, name, rules, spending, policy, policy_interval_s=1.0, summary_path=None):
    """The AuCaM CampaignSpec of one round: a workflow type per stage and per kind of model call.
    spending: the round's limits, which AuCaM enforces. idle_exit_s is None: a round waits for a model's answer."""
    grace_s = table["rounds"]["stop_grace_s"]
    llm = rules.launch_scheduler == "llm"       # the model says what starts: the table's caps are out of its way
    caps = {s: LLM_MAX_RUNNING if llm else table["parallel"][s] for s in STAGES}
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


def _end_reason(controller, exit_reason, unfinished):
    """Why the campaign ended: the controller's own reason, else compute running out, else AuCaM's."""
    if controller.end_reason:
        return controller.end_reason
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
