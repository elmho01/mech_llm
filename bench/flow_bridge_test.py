"""Flow bridge test: the stage subprocess path of Patch B, in small AuCaM campaigns without models or CAD.

    python bench/flow_bridge_test.py            run from the repo root, in the environment that runs the campaigns

A block like exec_campaign._run_stage runs a function on a thread; its runner.run_process calls go through
campaign/flow_bridge.FlowBridge as AsyncFlow tasks. Checks:
    output    exit code, stdout, stderr and the thread-count variables come back as with subprocess.run
    missing   a command that does not exist (a flow task reports exit code 127; subprocess.run would raise OSError)
    timeout   timeout_s raises subprocess.TimeoutExpired and the process is gone
    stop      AuCaM CANCEL, then switch.stop_now: the thread gets stopper.Stopped and the process is gone
    parallel  eight processes of one stage at once really run together (the backend has no hidden limit)
Every process still alive at the end is killed by this script.
"""
import asyncio
import concurrent.futures
import contextvars
import functools
import pathlib
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))      # the repo root
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))             # flow_cancel_test.py

from aucam import (CampaignBudget, CampaignController, CampaignDecision, CampaignManager, CampaignSpec,
                   PolicyResult, WorkflowConfig, WorkflowReporter)

from campaign.flow_bridge import FlowBridge
from core import runner, stopper
from flow_cancel_test import alive, kill_leftovers, read_pids

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"   {detail}"))


# ---------------- what the stage thread does, per scenario ----------------
def sleeper(folder, seconds=600):
    """A command that writes its pid and then sleeps (exec: the pid is the sleeper's own)."""
    return ["bash", "-c", f"echo $$ > {folder}/main.pid; exec sleep {seconds}"]


def w_output(folder):
    p = runner.run_process(["bash", "-c", "echo out $OMP_NUM_THREADS; echo err >&2; exit 3"], role="t", threads=2)
    return p.returncode, p.stdout, p.stderr


def w_missing(folder):
    try:
        return runner.run_process(["/no/such/command"], role="t").returncode
    except OSError as e:
        return f"OSError {e.errno}"


def w_timeout(folder):
    try:
        runner.run_process(sleeper(folder), role="t", timeout_s=2)
    except subprocess.TimeoutExpired:
        return "TimeoutExpired"


def w_stop(folder):
    try:
        runner.run_process(sleeper(folder), role="t")
    except stopper.Stopped:
        return "Stopped"


def w_parallel(folder):
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(contextvars.copy_context().run, runner.run_process, ["sleep", "3"], role="t")
                   for _ in range(8)]
        codes = [f.result().returncode for f in futures]
    return codes, time.monotonic() - t0


# ---------------- the campaign ----------------
def make_block(work, folder, result):
    async def block(reporter: WorkflowReporter, flow=None):
        switch = stopper.Switch()
        stage = functools.partial(runner.with_flow, FlowBridge(flow, asyncio.get_running_loop()).run,
                                  functools.partial(work, folder))
        t0 = time.monotonic()
        task = asyncio.ensure_future(asyncio.to_thread(switch.run, stage))
        while not (await asyncio.wait({task}, timeout=0.2))[0]:
            if await reporter.poll() == CampaignDecision.CANCEL:      # what _run_stage does, with the grace at 0
                switch.stop_now("cancelled by the test")
        result["seconds"] = time.monotonic() - t0
        try:
            result["value"] = task.result()
        except BaseException as e:                                    # Stopped is not an Exception
            result["value"] = e
    return block


class Controller(CampaignController):
    """Sends CANCEL once the process has written its pid (if cancel), and ends the campaign when the block is done."""

    def __init__(self, folder, cancel, result):
        super().__init__()
        self.folder, self.cancel, self.result, self.sent, self.t0 = folder, cancel, result, False, time.monotonic()

    def decide(self, obs):
        res = PolicyResult()
        if self.cancel and not self.sent and read_pids(self.folder) and obs.get("wf_types"):
            self.sent = True
            res.decisions = {wf: CampaignDecision.CANCEL for wf in obs["wf_types"]}
        res.terminate = "seconds" in self.result or time.monotonic() - self.t0 > 90
        return res


def run_scenario(work, folder, cancel=False):
    result = {}
    wf = WorkflowConfig(name="stage", block=make_block(work, folder, result), spending_limit={"cpu_hours": 1000.0},
                        resources={"cpus": 1}, cancel_grace_s=5)
    spec = CampaignSpec(
        name="flow_bridge", budget=CampaignBudget(capacity={"cpus": 16}, max_concurrent_workflows=1,
                                                  max_concurrency_per_workflow=1, spending={}),
        controller=Controller(folder, cancel, result), workflows=[wf], policy_interval_s=0.2, idle_exit_s=None,
        shutdown_timeout_s=10.0)
    try:
        asyncio.run(asyncio.wait_for(CampaignManager(install_signal_handlers=False).run(spec), timeout=120))
    except Exception as e:
        result["value"] = result.get("value") or f"{type(e).__name__}: {e}"
    pids = read_pids(folder)
    gone = not any(alive(p) for p in pids.values())
    kill_leftovers(pids)
    return result, gone


def main():
    with tempfile.TemporaryDirectory(prefix="flow_bridge_") as tmp:
        for name, work, cancel in (("output", w_output, False), ("missing", w_missing, False),
                                   ("timeout", w_timeout, False), ("stop", w_stop, True),
                                   ("parallel", w_parallel, False)):
            folder = pathlib.Path(tmp) / name
            folder.mkdir()
            print(f"\n[{name}]")
            result, gone = run_scenario(work, folder, cancel)
            value = result.get("value")
            if name == "output":
                check("exit code, stdout (with OMP_NUM_THREADS=2) and stderr come back", value == (3, "out 2\n", "err\n"), value)
            elif name == "missing":
                print(f"  information only: {value!r}")
            elif name == "timeout":
                check("TimeoutExpired after about 2 s", value == "TimeoutExpired" and 1.5 < result["seconds"] < 9, result)
                check("the process is gone", gone)
            elif name == "stop":
                check("the thread got stopper.Stopped", value == "Stopped", value)
                check("within 10 s of the cancel", result.get("seconds", 99) < 20, result)
                check("the process is gone", gone)
            else:
                check("all eight exited 0", isinstance(value, tuple) and set(value[0]) == {0}, value)
                check("they ran together (under 8 s; one after the other is 24 s)",
                      isinstance(value, tuple) and value[1] < 8, value)
    print("\n" + "=" * 60)
    print("PASS" if all(RESULTS) else "FAIL: send me this output")
    raise SystemExit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
