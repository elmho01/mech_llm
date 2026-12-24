"""The link to AuCaM. Every round of a session is one AuCaM campaign, and this file builds and runs it.

    session = AucamSession(workdir=folder, mode=LLMMode)
    run = session.run_round(jobs, workdir=..., name=..., spending=...)      one campaign; returns a RoundRun
    with session.model_calls("plan", 1): ...                                model calls between rounds, outside AuCaM
    session.spent()                                                         what the session has been charged so far

Inside a round, every stage launch (design, setup, solve) and every model call (calls.py) is an AuCaM workflow:

  a stage workflow   runs one function of stages/launch.py on a worker thread and reports where its record is. The
                     programs it starts are AsyncFlow tasks (FlowBridge)
  a call workflow    makes one model call and reports its tokens and dollars

A workflow reports every REPORT_EVERY_S while it runs, which also tells AuCaM that it is alive.

Stopping. When AuCaM cancels a workflow, its programs are killed and its switch (processes.py) cuts off what its thread
waits on. When the controller ends a round it fires the round's switch, and every stage reports that it was stopped.
"""
import asyncio
import contextlib
import functools
import json
import pathlib
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass

from aucam import CampaignBudget, CampaignManager, CampaignSpec, WorkflowConfig, WorkflowReporter

from campaign import books, calls
from controller.campaign_log import stage_word
from core import meter, processes, runlog
from core.schemas import JobSpec, RunSettings
from stages.launch import design_stage, setup_stage, solve_stage

# ---- the machine, and what each stage takes of it ----
CPUS = 16                 # threads that all CPU work of a round shares
GPU_SLOTS = 2             # local model calls at once (OLLAMA_NUM_PARALLEL)
PARALLEL = {"design": 2, "setup": 2, "solve": 4}      # launches of a stage at once (in llm mode the model decides)
# what a launch holds while it runs. It waits until that is free, and is charged for it times its run time
CLAIMS = {"design": {"cpus": 1, "gpus": 1},
          "setup": {"cpus": 1, "gpus": 1},
          "solve": {"cpus": 4}}                       # a solve claims its solver_threads
# AuCaM cancels a launch that spends more. 0.10 gpu_hours is 360 s of a design. Keep the solve limit above timeout_s
# times solver_threads (300 s x 4 = 0.33 cpu_hours), or AuCaM cancels a solve before its own timeout
LIMITS = {"design": {"cpu_hours": 0.10, "gpu_hours": 0.10},
          "setup": {"cpu_hours": 0.15, "gpu_hours": 0.15},
          "solve": {"cpu_hours": 0.35}}
STAGES = tuple(CLAIMS)

LLM_MAX_RUNNING = 16      # in place of PARALLEL when the model starts the launches: only a guard
REPORT_EVERY_S = 2.0
STALE_TIMEOUT_S = 30.0    # AuCaM cancels a workflow that reported nothing for this long
THREADS_EXIT_S = 30       # how long the stage threads of an ended round may take to leave

STAGE_FUNCTIONS = {"design": design_stage, "setup": setup_stage, "solve": solve_stage}
_ROUNDS = {}              # round name -> its controller. AuCaM calls a workflow with only a context, which has the name


# ---------------- a stage's programs ----------------
class FlowBridge:
    """Runs the programs of a stage as AsyncFlow tasks, so that cancelling the stage kills them."""

    def __init__(self, flow, loop):
        self.flow, self.loop = flow, loop

    def run(self, cmd, limits, timeout_s):
        """Run cmd and wait for it, on a stage thread. limits: environment variables to set. Returns (returncode,
        stdout, stderr); raises subprocess.TimeoutExpired or CancelledError. The output goes to files, so a program
        that writes a lot cannot block."""
        with tempfile.TemporaryDirectory() as tmp:
            out, err, code = (pathlib.Path(tmp) / name for name in ("out", "err", "code"))
            exports = "".join(f"export {k}={v}; " for k, v in limits.items())
            script = f"{exports}{shlex.join(map(str, cmd))} > {out} 2> {err}; echo $? > {code}"
            task = asyncio.run_coroutine_threadsafe(self._task(script, timeout_s), self.loop)
            with processes.stoppable(task.cancel):
                try:
                    task.result()
                except asyncio.TimeoutError:
                    raise subprocess.TimeoutExpired(cmd, timeout_s) from None
            return int(code.read_text()), out.read_text(errors="replace"), err.read_text(errors="replace")

    async def _task(self, script, timeout_s):
        @self.flow.executable_task(capture_stdio=True)
        async def command():
            return f"bash -c {shlex.quote(script)}"

        await asyncio.wait_for(command(task_description={}), timeout_s)


@contextlib.contextmanager
def asyncflow_dir(path):
    """Keep AsyncFlow's session folders under `path`. AuCaM does not pass it a folder, so without this they would go
    into whatever folder the run was started from."""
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
        yield
    finally:
        WorkflowEngine.create = original


# ---------------- the stage workflows ----------------
class StageFailed(RuntimeError):
    """Raised inside a workflow whose stage failed, so AuCaM counts the workflow as failed."""


def _stage_call(controller, stage, ctx, job, settings):
    """The stage function with everything it takes, ready to call."""
    args, kwargs = (), {}
    if stage == "setup":
        args = (ctx["try_dir"],)
        if ctx.get("choice"):                         # the same faces are meshed again
            kwargs = {k: ctx[k] for k in ("choice", "view_path", "setup_warnings")}
    elif stage == "solve":
        args = (ctx["try_dir"], ctx["choice"])
        kwargs = {k: ctx[k] for k in ("setup_dir", "view_path", "setup_warnings")}
    return functools.partial(
        STAGE_FUNCTIONS[stage], job, settings, ctx["workdir"], *args, **kwargs, hint=ctx.get("hint"),
        launch_no=ctx["launch_no"], cancel=lambda: controller.cancel_reason(ctx["design_id"]),
        run_id=controller.campaign_name)


def _start_text(stage, ctx, settings):
    """The event line for a launch that really begins now (AuCaM starts it when what it claims is free)."""
    n, waited = ctx["launch_no"], time.time() - ctx["requested_at"]
    detail = ""
    if stage == "solve":
        level = "" if settings.model_checks_setup else f"{settings.fidelity} fidelity, "
        detail = f" ({level}{settings.solver_threads} solver thread(s))"
    elif stage == "setup" and ctx.get("choice"):
        detail = " (same faces, another mesh)"
    return (f"AuCaM: started {ctx['design_id']} on {stage_word(stage)}" + (f" (try {n})" if n > 1 else "") + detail
            + (f", after {waited:.0f}s in the queue" if waited >= 1 else ""))


async def _watch(task, report, each=None):
    """Until `task` is done: report every REPORT_EVERY_S, and call `each` every poll."""
    last = time.monotonic()
    while not (await asyncio.wait({task}, timeout=calls.POLL_S))[0]:
        if each:
            each()
        if time.monotonic() - last >= REPORT_EVERY_S:
            last = time.monotonic()
            await report()


async def _run_stage(stage, reporter, ctx, flow):
    controller = _ROUNDS[ctx["campaign"]]
    broker = controller.broker
    design_id, launch_no, round_no = ctx["design_id"], ctx["launch_no"], controller.round_no
    key = f"{design_id}/{stage}/{launch_no}"                    # llm_mode.launch_key
    row = [round_no, stage, design_id, launch_no]               # its ledger row
    switch = controller.switch.child()                          # AuCaM cancelling this launch stops it alone
    nothing = meter.blank()                                     # a stage's model calls report their own use

    # a first report, so that a workflow that dies before its stage record still tells the controller whose it was
    running = {"design_id": design_id, "stage": stage, "status": "running", "row": row}
    report = functools.partial(reporter.emit, score=running, metrics=nothing)
    await report()

    job, settings = JobSpec.model_validate(ctx["job"]), RunSettings.model_validate(ctx["settings"])
    processes.THREADS.set(settings.solver_threads if stage == "solve" else CLAIMS[stage]["cpus"])
    controller.log.event(_start_text(stage, ctx, settings))
    ids = {"round": round_no, "design_id": design_id, "stage": stage, "launch_no": launch_no}
    runlog.write("launch", **ids, settings=settings.model_dump(mode="json"), hint=ctx.get("hint"),
                 try_dir=ctx.get("try_dir"), choice=ctx.get("choice"), setup_dir=ctx.get("setup_dir"))

    call = functools.partial(runlog.run_about, ids, _stage_call(controller, stage, ctx, job, settings))
    if flow is not None:
        call = functools.partial(processes.with_flow, FlowBridge(flow, asyncio.get_running_loop()).run, call)
    broker.stage_started(key, tuple(row))
    try:
        done = asyncio.ensure_future(asyncio.to_thread(switch.run, calls.run_in, broker, key, call))
        await _watch(done, report)
        rec = done.result()
    except asyncio.CancelledError:      # AuCaM cancelled this launch
        controller.log.event(f"AuCaM: cancelled {design_id} {stage_word(stage)}")
        broker.refuse(key, "AuCaM cancelled it")
        switch.stop_now("AuCaM cancelled it")
        raise
    finally:
        broker.stage_ended(key)
    runlog.write("stage_result", **ids, status=rec.status, reason=rec.reason, error=rec.error, signals=rec.signals,
                 warnings=rec.warnings, record_path=rec.record_path)
    await reporter.emit(metrics=nothing, score={**running, "status": rec.status, "reason": rec.reason,
                                                "record_path": rec.record_path})
    if rec.status == "failed":
        raise StageFailed(f"{stage} failed for {design_id}: {rec.reason}")


async def design_block(reporter: WorkflowReporter, context=None, flow=None):
    await _run_stage("design", reporter, context, flow)


async def setup_block(reporter: WorkflowReporter, context=None, flow=None):
    await _run_stage("setup", reporter, context, flow)


async def solve_block(reporter: WorkflowReporter, context=None, flow=None):
    await _run_stage("solve", reporter, context, flow)


# ---------------- the model call workflow ----------------
async def call_block(reporter: WorkflowReporter, context=None):
    """One model call (calls.Request)."""
    broker = _ROUNDS[context["campaign"]].broker
    req = broker.start(context["call_id"])
    if req is None:                     # nothing waits for it any more
        await reporter.emit(score={"call": context["call_id"], "status": "dropped"}, metrics=meter.blank())
        return
    score = {"call": req.id, "role": req.role, "status": "running", "row": req.row}

    def report():
        return reporter.emit(score=score, metrics=dict(req.used))

    def stop_if_abandoned():            # a local call's connection is closed
        if req.abandoned.is_set():
            req.switch.stop_now("nothing waits for this call any more")

    done, why = None, "AuCaM cancelled the model call"
    try:
        await report()
        done = asyncio.ensure_future(asyncio.to_thread(req.run))
        await _watch(done, report, each=stop_if_abandoned)
        await reporter.emit(score={**score, "status": "done"}, metrics=dict(req.used))
    finally:
        if done is None or not done.done():
            req.switch.stop_now(why)
            broker.finish(req, why)
        else:
            broker.finish(req)


# ---------------- the campaign of a round ----------------
def build_spec(controller, spending, summary_path):
    """The AuCaM CampaignSpec of one round: a workflow type per stage and per kind of model call."""
    def workflow(name, block, limit, resources, most):
        return WorkflowConfig(name=name, block=block, spending_limit=dict(limit), resources=dict(resources),
                              max_running=most, launch_on_start=False, learn=False, stale_timeout_s=STALE_TIMEOUT_S)

    parallel = dict.fromkeys(STAGES, LLM_MAX_RUNNING) if controller.model_starts_launches else PARALLEL
    blocks = {"design": design_block, "setup": setup_block, "solve": solve_block}
    call_parallel = {calls.LOCAL_CALL: 2 * GPU_SLOTS, calls.CLOUD_CALL: calls.CLOUD_CALLS_AT_ONCE}
    flows = [workflow(s, blocks[s], LIMITS[s], CLAIMS[s], parallel[s]) for s in STAGES]
    flows += [workflow(t, call_block, calls.LIMITS[t], {"cpus": calls.CPU_SLIVER}, n) for t, n in call_parallel.items()]

    # the slivers of CPU that model calls claim come on top of the threads the stages share
    cpus = CPUS + sum(call_parallel.values()) * calls.CPU_SLIVER
    most = [*parallel.values(), *call_parallel.values()]
    budget = CampaignBudget(max_concurrent_workflows=sum(most), max_concurrency_per_workflow=max(most),
                            capacity={"cpus": cpus, "gpus": GPU_SLOTS}, spending=spending,
                            target_utilization=None)     # AuCaM must not run fewer workflows on a busy machine
    return CampaignSpec(name=controller.campaign_name, budget=budget, controller=controller, workflows=flows,
                        policy_interval_s=1.0, idle_exit_s=None, scheduling_policy=controller.start_policy(),
                        summary_path=summary_path, shutdown_timeout_s=60)


async def _run_campaign(controller, spec, asyncflow_folder):
    """Run AuCaM's campaign to its end. Returns why AuCaM says it ended."""
    try:
        with asyncflow_dir(asyncflow_folder):
            outcome = await CampaignManager(install_signal_handlers=False).run(spec)
    except BaseException:                    # Ctrl+C or a crash: nothing is waited for
        controller.switch.stop_now("interrupted")
        controller.broker.close("interrupted")
        raise
    controller.broker.close("the round is over")      # no workflow will make another call
    # stage threads that still run are stopped, and given a moment to leave
    if controller.switch.busy:
        controller.switch.stop_now("the round is over")
    deadline = time.time() + THREADS_EXIT_S
    while controller.switch.busy and time.time() < deadline:
        await asyncio.sleep(0.5)
    return str(outcome.exit_reason)


@dataclass
class RoundRun:
    """What one round did."""
    results: dict                        # design_id -> ResultRecord
    dispositions: dict                   # design_id -> kept, failed, cancelled, discarded
    controller: object                   # the mode's controller: its designs, records and decisions
    end_reason: str                      # requirements_met, compute_exhausted, no_further_work, all_finished, ...


class AucamSession:
    """The AuCaM campaigns of one session, one per round, and the ledger they share."""

    def __init__(self, *, workdir, mode, name, settings=None, round_check_every=None, summary_path=None):
        """mode: the mode's class (controller/). settings, round_check_every: what the command line changes of it."""
        self.workdir = pathlib.Path(workdir).resolve()
        self.mode, self.settings, self.round_check_every = mode, settings or {}, round_check_every
        self.summary_path = summary_path
        self.book = books.Ledger(self.workdir)
        runlog.start(self.workdir)
        runlog.write("run_start", name=name, mode=mode.mode, mode_settings=mode.all_settings(), changed=self.settings,
                     machine={"cpus": CPUS, "gpu_slots": GPU_SLOTS, "parallel": PARALLEL, "claims": CLAIMS,
                              "limits": LIMITS})

    @contextlib.contextmanager
    def model_calls(self, stage, round_no):
        """Model calls on this thread inside the block run outside AuCaM and are booked on the row (round, stage)."""
        started = time.time()
        with meter.counting() as used, runlog.about(round=round_no, stage=stage):
            try:
                yield
            finally:
                self.book.book((round_no, stage, "", 0), used, time.time() - started)

    def spent(self):
        """What the session has been charged so far, in the dimensions of a spending limit."""
        return books.spending(self.book.rows())

    def run_round(self, jobs, *, workdir, name, spending=None, stop=None, round_info=None, **options):
        """One round over `jobs`, as its own AuCaM campaign. spending: this round's limits. stop: the threading.Event
        that is set when you type stop. round_info: base.RoundInfo. options: the others of base.StageController."""
        controller = self.mode(jobs, workdir=workdir, name=name, spending=spending, round_info=round_info,
                               settings=self.settings, round_check_every=self.round_check_every, **options)
        controller.costs.ledger = self.book
        if stop is not None:
            controller.stop = stop
            controller.log.event("type stop (or q) and press Enter to end the run")
        # for the live view: where this round's session is, and the limits of the round
        (controller.workdir / "run.json").write_text(json.dumps(
            {"run_id": name, "session": str(self.workdir), "round": controller.round_no, "spending": spending or {}}))
        spec = build_spec(controller, {k: v for k, v in (spending or {}).items() if v}, self.summary_path)
        _ROUNDS[name] = controller
        try:
            why = asyncio.run(_run_campaign(controller, spec, self.workdir / "asyncflow"))
        finally:
            controller.switch.stop_now()                # whatever is left, such as a dropped planner call
            _ROUNDS.pop(name, None)
            controller.shutdown()
        return self._result(controller, why)

    def _result(self, controller, why):
        """why: AuCaM's reason. The controller's own counts first."""
        finished = controller.all_terminal()
        if not finished:
            controller.close_unfinished(why)
        if controller.end_reason:
            why = controller.end_reason
        elif finished:
            why = "all_finished"
        elif "spend" in why.lower() or "budget" in why.lower():
            why = "compute_exhausted"
        rows = [r for r in self.book.rows(round=controller.round_no) if r["stage"] not in ("plan", "evolution")]
        spent = books.spending(rows)
        shown = {k: round(spent.get(k, 0), 4) for k in controller.costs.limits or ("cpu_hours", "gpu_hours", "usd")}
        word = "round" if controller.round is not None else "campaign"
        controller.log.event(f"AuCaM: {word} over ({why}; spent {shown})")
        return RoundRun(results={d: s.result for d, s in controller.designs.items()},
                        dispositions={d: s.disposition for d, s in controller.designs.items()},
                        controller=controller, end_reason=why)
