"""Flow cancel test: does cancelling an AuCaM workflow kill the processes its flow task started?

This is the gate for Patch B (stage subprocesses as AsyncFlow executable tasks). Patch B only helps if a
cancelled flow task really stops its process tree. Run from the repo root, in the environment that runs the campaigns:

    python bench/flow_cancel_test.py                       the five scenarios below
    python bench/flow_cancel_test.py --inp PATH/job.inp    also a real ccx run (a copy of the .inp is solved)
    python bench/flow_cancel_test.py --only plain tree     some scenarios only

Scenarios (each is a one-workflow AuCaM campaign whose block awaits an executable task):
    plain     one process (sleep 600). AuCaM cancels the workflow; the process must die.
    tree      a shell with a subshell and a grandchild. All three must die (tests the process-group kill).
    timeout   no AuCaM cancel: the block gives up after TIMEOUT_S with asyncio.wait_for. All three must die.
    setsid    a shell, a child and a grandchild that starts its own session (setsid). Information only: it may escape.
    thread    control, no flow task: the block waits on subprocess.run in a thread, as the stages do today.
              The process is expected to survive (it shows the checker sees survivors).
    ccx       only with --inp: a real ccx solve. It must die.

The result is PASS when plain, tree, timeout (and ccx if given) leave nothing alive. Every process that is still
alive at the end is killed by this script, so nothing is left running. Nothing here touches a campaign folder.
"""
import argparse
import asyncio
import importlib.metadata as metadata
import os
import pathlib
import shlex
import shutil
import signal
import subprocess
import tempfile
import time

from aucam import (CampaignBudget, CampaignController, CampaignDecision, CampaignManager, CampaignSpec,
                   PolicyResult, WorkflowConfig, WorkflowReporter)

TIMEOUT_S = 3           # the timeout scenario gives up after this long
CANCEL_GRACE_S = 1      # AuCaM's grace before it forces the cancel
START_WAIT_S = 30       # how long to wait for the processes to appear


# ---------------- looking at processes ----------------
def alive(pid):
    """True while the process exists and is not a zombie."""
    try:
        state = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


def read_pids(folder):
    """{name: pid} of the <name>.pid files the commands write."""
    pids = {}
    for f in pathlib.Path(folder).glob("*.pid"):
        try:
            pids[f.stem] = int(f.read_text().strip())
        except ValueError:
            pass            # half written
    return pids


def kill_leftovers(pids):
    """SIGKILL what is still alive, and its process group. Returns the names that were alive."""
    left = [n for n, p in pids.items() if alive(p)]
    for n in left:
        try:
            group = os.getpgid(pids[n])
            if group != os.getpgrp():       # never this script's own group: a process started from a thread is in it
                os.killpg(group, signal.SIGKILL)
            os.kill(pids[n], signal.SIGKILL)
        except OSError:
            pass
    return left


# ---------------- the commands ----------------
def commands(folder, inp=None, ccx="ccx"):
    """scenario -> (command, pid names it writes, names that must die, how the block waits)."""
    d = shlex.quote(str(folder))
    tree = (f"echo $$ > {d}/main.pid; (sleep 600 & echo $! > {d}/child.pid; wait) & echo $! > {d}/sub.pid; wait")
    out = {
        "plain": (f"echo $$ > {d}/main.pid; exec sleep 600", ["main"], ["main"], "await"),
        "tree": (tree, ["main", "sub", "child"], ["main", "sub", "child"], "await"),
        "timeout": (tree, ["main", "sub", "child"], ["main", "sub", "child"], "wait_for"),
        "setsid": (f"echo $$ > {d}/main.pid; setsid sleep 600 & echo $! > {d}/escaped.pid; sleep 600 & "
                   f"echo $! > {d}/child.pid; wait", ["main", "escaped", "child"], [], "await"),
    }
    if inp:
        stem = shlex.quote(pathlib.Path(inp).stem)
        out["ccx"] = (f"echo $$ > {d}/main.pid; cd {d}; {shlex.quote(ccx)} -i {stem} & echo $! > {d}/child.pid; wait",
                      ["main", "child"], ["main", "child"], "await")
    out["thread"] = (f"echo $$ > {d}/main.pid; sleep 600 & echo $! > {d}/child.pid; wait", ["main", "child"], [], "thread")
    return out


# ---------------- the campaign ----------------
def make_block(command, how):
    async def block(reporter: WorkflowReporter, flow=None):
        if how == "thread":                     # what the stages do now: no flow task
            await asyncio.to_thread(subprocess.run, ["bash", "-c", command], timeout=90)   # bounded: asyncio.run waits for it
            return

        @flow.executable_task(capture_stdio=True)
        async def run():
            return f"bash -c {shlex.quote(command)}"

        task = run(task_description={})
        if how == "wait_for":
            try:
                await asyncio.wait_for(task, TIMEOUT_S)
            except asyncio.TimeoutError:
                pass
        else:
            await task
    return block


class Watcher(CampaignController):
    """Waits for the processes to exist, cancels the workflow (unless the block times out by itself), then
    samples every poll which of them are gone. Ends the campaign when all are, or after wait_s."""

    def __init__(self, folder, expect, cancel, wait_s):
        super().__init__()
        self.folder, self.expect, self.cancel, self.wait_s = folder, expect, cancel, wait_s
        self.t0, self.t_cancel = time.monotonic(), None
        self.pids, self.gone, self.alive_at_cancel = {}, {}, {}
        self.cancel_type, self.problem, self.left = None, None, []

    def decide(self, obs):
        res, now = PolicyResult(), time.monotonic()
        found = read_pids(self.folder)
        if self.t_cancel is None:
            if all(n in found for n in self.expect) and obs.get("wf_types"):
                self.pids, self.t_cancel = found, now
                self.alive_at_cancel = {n: alive(p) for n, p in found.items()}
                if self.cancel:
                    for wf in obs["wf_types"]:
                        res.decisions[wf] = CampaignDecision.CANCEL
            elif now - self.t0 > START_WAIT_S:
                self.problem = "the processes never started"
                res.terminate = True
            return res
        for name, pid in self.pids.items():
            if name not in self.gone and not alive(pid):
                self.gone[name] = now - self.t_cancel
        if len(self.gone) == len(self.pids) or now - self.t_cancel > self.wait_s:
            self.left = kill_leftovers(self.pids)       # a thread waiting on one would hold the campaign open
            res.terminate = True
        return res

    def on_complete(self, result):
        super().on_complete(result)
        self.cancel_type = getattr(result, "cancel", None)


def run_scenario(name, spec_row, folder, wait_s):
    command, names, must_die, how = spec_row
    watcher = Watcher(folder, names, cancel=how != "wait_for", wait_s=wait_s)
    wf = WorkflowConfig(name=name, block=make_block(command, how), spending_limit={"cpu_hours": 1000.0},
                        resources={"cpus": 1}, cancel_grace_s=CANCEL_GRACE_S)
    spec = CampaignSpec(
        name=f"flow_cancel_{name}",
        budget=CampaignBudget(capacity={"cpus": 16}, max_concurrent_workflows=1, max_concurrency_per_workflow=1,
                              spending={}),
        controller=watcher, workflows=[wf], policy_interval_s=0.2, idle_exit_s=None, shutdown_timeout_s=10.0)
    try:
        asyncio.run(asyncio.wait_for(CampaignManager(install_signal_handlers=False).run(spec), timeout=START_WAIT_S + wait_s + 60))
    except Exception as e:                      # a campaign that fails to run is a result too
        watcher.problem = watcher.problem or f"{type(e).__name__}: {e}"
    watcher.left = watcher.left or kill_leftovers(watcher.pids)    # always: nothing may be left running
    return watcher, must_die


# ---------------- the report ----------------
def versions():
    out = []
    for dist in ("aucam", "radical.asyncflow", "rhapsody-py", "rhapsody"):
        try:
            out.append(f"{dist} {metadata.version(dist)}")
        except metadata.PackageNotFoundError:
            pass
    return ", ".join(out) or "versions not found"


def report(name, watcher, must_die):
    """Print one scenario. Returns True / False for the gate, None for information only."""
    print(f"\n[{name}]")
    if watcher.problem and not watcher.pids:
        print(f"  INVALID: {watcher.problem}")
        return False
    ended_early = [n for n, up in watcher.alive_at_cancel.items() if not up]
    if ended_early:
        print(f"  INVALID: {', '.join(ended_early)} had already ended when the cancel was sent (the run was too short)")
        return False
    since = "the cancel" if watcher.cancel else f"the processes were seen (the block gives up after {TIMEOUT_S} s)"
    print(f"  cancel type reported by AuCaM: {watcher.cancel_type}")
    for n in watcher.pids:
        print(f"  {n:8s} " + (f"gone {watcher.gone[n]:5.1f} s after {since}" if n in watcher.gone
                              else "STILL ALIVE at the end (killed by this script)"))
    if not must_die:
        print(f"  information only. Alive at the end: {', '.join(watcher.left) or 'none'}")
        return None
    ok = all(n in watcher.gone for n in must_die)
    print("  PASS" if ok else f"  FAIL: still alive: {', '.join(n for n in must_die if n not in watcher.gone)}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inp", help="a ccx .inp file to solve in the ccx scenario (a copy is used)")
    ap.add_argument("--ccx", default="ccx", help="the ccx command")
    ap.add_argument("--only", nargs="+", help="scenarios to run (default: all)")
    ap.add_argument("--wait", type=float, default=30.0, help="seconds to wait for the processes to go (default 30)")
    a = ap.parse_args()

    print(f"flow cancel test | {versions()} | AsyncFlow's kill grace is 5 s by default")
    work = pathlib.Path(tempfile.mkdtemp(prefix="flow_cancel_"))
    gate = {}
    try:
        for name in (a.only or []) or list(commands(work, a.inp, a.ccx)):
            folder = work / name
            folder.mkdir()
            rows = commands(folder, a.inp, a.ccx)
            if name not in rows:
                print(f"\n[{name}] skipped: not a scenario here (ccx needs --inp)")
                continue
            if name == "ccx":
                shutil.copy(a.inp, folder)
            watcher, must_die = run_scenario(name, rows[name], folder, a.wait)
            gate[name] = report(name, watcher, must_die)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    checked = {n: ok for n, ok in gate.items() if ok is not None}
    print("\n" + "=" * 60)
    if checked and all(checked.values()):
        print("PASS: a cancelled flow task leaves no process behind. Patch B can go ahead.")
    elif checked.get("plain") and not all(checked.values()):
        print("PARTIAL: the main process dies but its children do not: Patch B needs the process group "
              "(or a different backend). Send me this output.")
    else:
        print("FAIL: cancelling a flow task does not stop its process. Keep the current kill; send me this output.")
    raise SystemExit(0 if checked and all(checked.values()) else 1)


if __name__ == "__main__":
    main()
