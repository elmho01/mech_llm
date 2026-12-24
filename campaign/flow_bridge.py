"""A stage's subprocesses as AsyncFlow tasks.

The stage functions are plain code on a worker thread. processes.py hands every subprocess it would start to
FlowBridge.run, which makes it an AsyncFlow executable task and waits for it. AsyncFlow then does what the stage's
own code used to do by hand: it starts the process in its own process group, and when the task is cancelled it
stops the whole group (SIGTERM, then SIGKILL after its term_grace, 5 s). bench/flow_cancel_test.py checks that.

What cancels a task: the stage's Switch (processes.py: the grace period of a round end or of AuCaM's cancel is over,
or the design was discarded) and the call's own time limit. A cancelled call raises
concurrent.futures.CancelledError on the thread (processes.run_process turns it into processes.Stopped).

The command's output goes to files, not to the task: a process that writes a lot cannot block on a pipe, and nothing
depends on how AsyncFlow hands back stdout.
"""
import asyncio
import pathlib
import shlex
import subprocess
import tempfile

from core import processes


class FlowBridge:
    """The flow engine and event loop of a campaign, for the stage threads of its workflows."""

    def __init__(self, flow, loop):
        self.flow, self.loop = flow, loop

    def run(self, cmd, limits, timeout_s):
        """Run cmd as a flow task and wait for it, on a stage thread. limits: environment variables to set.
        Returns (returncode, stdout, stderr); raises subprocess.TimeoutExpired or CancelledError."""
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
