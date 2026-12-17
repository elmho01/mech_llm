"""One AuCaM campaign for a whole session: rounds run in it one after another, and every model call between them
is made in it.

    campaign = LiveCampaign(name="campaign_llm_...", workdir=folder, table=table, spending=limits)
    campaign.run(drive)                       # drive(campaign) runs on its own thread, AuCaM on this one

    inside drive(campaign):
        with campaign.model_calls("plan", 1): ...   # llm.complete() here is an AuCaM workflow
        run = campaign.run_round(jobs, mode=..., workdir=..., name=..., ...)   # an exec_campaign.CampaignRun
        campaign.spent()                      # what AuCaM has charged the session so far

AuCaM holds one budget for the session: its campaign limits are the session's --spending, and its ledger is the
only record of spend (ledger.py shows it, one row per stage). A round's own limits (a share of the session's) are
checked by the round's controller against AuCaM's figures.

Why the two threads: the questions between rounds (approve the plan, the evolution agent's changes) block while
the user thinks. AuCaM keeps polling meanwhile; an idle campaign is not ended (idle_exit_s None).
"""
import asyncio
import contextlib
import json
import pathlib
import threading
import time

from aucam import CampaignController, CampaignManager, PolicyResult
from aucam.scheduler import FIFOSchedulingPolicy

from campaign import calls
from campaign import exec_campaign as X
from campaign import ledger
from core import runlog
from core import stopper
from controller.campaign_controller import CancelBoard, StageController, aucam_cancel_reason, call_requests
from controller.gpu_policy import GpuUsagePolicy, LLMStartPolicy
from controller.mode_rules import load_mode
from core.value_table import load_table

LOST_AFTER_S = 30.0       # a round waiting this long for launches AuCaM neither runs nor holds: it dropped them


class RoundPolicy(FIFOSchedulingPolicy):
    """AuCaM has one scheduling policy per campaign, and each round has its own rules: this hands AuCaM's question
    to the running round's policy. (Model calls have priority CRITICAL and no policy is asked about them.)"""

    def __init__(self):
        self.inner = None

    def select(self, candidates, ctx):
        inner = self.inner
        return super().select(candidates, ctx) if inner is None else inner.select(candidates, ctx)


class SessionController(CampaignController):
    """The AuCaM controller of a session. While a round runs, its StageController decides; between rounds only
    the model calls the session asks for are launched. Every result is filed in the ledger."""

    def __init__(self, book, broker, policy):
        super().__init__(launch=[])
        self.book, self.broker, self.policy = book, broker, policy
        self.round = None                      # the StageController of the running round
        self._next = None                      # one handed over by the session thread
        self.round_done = threading.Event()
        self.finished = False                  # the session is over: end the campaign
        self.view, self.polls = None, 0        # AuCaM's last budget observation
        self._lost_since = None

    def start_round(self, controller, policy):
        """Called on the session thread; the next poll picks it up."""
        self.round_done.clear()
        self._next = controller, policy

    def decide(self, obs):
        result = PolicyResult()
        view = (obs or {}).get("budget")
        if view is not None:
            self.view = view
            self.book.budget(view)
        self.polls += 1
        if self._next is not None:
            (self.round, self.policy.inner), self._next, self._lost_since = self._next, None, None
        if self.round is None:
            stuck = self.broker.fail_stalled()
            if stuck is not None:
                print(f"AuCaM did not start a {stuck.role} model call: not enough of the budget is left for it")
            result.launch_requests += call_requests(self.broker)
        else:
            step = self.round.decide(obs)
            result.launch_requests += step.launch_requests
            if step.terminate or self._lost(obs, step):
                self.policy.inner, self.round = None, None
                self.round_done.set()
        result.terminate = self.finished and self.round is None
        return result

    def _lost(self, obs, step):
        """True when the round waits for stages that AuCaM no longer runs or queues (it drops a launch that does
        not fit what is left of the budget, and tells no one): the round is then closed."""
        queued = getattr((obs or {}).get("queue_snapshot"), "total_queued", 1)
        running = sum(((obs or {}).get("running") or {}).values())
        waiting = any(d.inflight for d in self.round.designs.values())
        if step.launch_requests or queued or running or not waiting:
            self._lost_since = None
            return False
        self._lost_since = self._lost_since or time.time()
        if time.time() - self._lost_since < LOST_AFTER_S:
            return False
        self.round.give_up_lost()
        return True

    def is_goal_reached(self):
        return False              # the session ends the campaign: AuCaM's reason is controller_terminate

    def on_complete(self, result):
        super().on_complete(result)
        self._file(result)
        if result.workflow_type not in (calls.LOCAL_CALL, calls.CLOUD_CALL) and self.round is not None:
            self.round.on_complete(result)

    def _file(self, result):
        """Put one AuCaM result on its ledger row."""
        score = result.final_score if isinstance(result.final_score, dict) else {}
        row = score.get("row")
        if not row:
            return
        if result.workflow_type in (calls.LOCAL_CALL, calls.CLOUD_CALL):
            self.book.charge(row, result, call="local" if result.workflow_type == calls.LOCAL_CALL else "cloud")
            return
        status = score.get("status")
        if status == "running":               # no stage record: AuCaM cancelled it, or it crashed
            status = "cancelled" if result.returncode == -1 else "crashed"
        self.book.charge(row, result, status=status, ran_on=score.get("ran_on"),
                         note=aucam_cancel_reason(result) or score.get("reason"))


def _wait_for_stages(switch, grace_s):
    """A round can end while stage threads still run: they get the grace period and are then stopped."""
    if switch.busy:
        switch.arm("the round is over", grace_s)
    deadline = time.time() + grace_s + 30
    while switch.busy and time.time() < deadline:
        time.sleep(0.5)


class LiveCampaign:
    def __init__(self, *, name, workdir, table=None, mode="rules", spending=None, policy_interval_s=1.0,
                 summary_path=None):
        """spending: the limits of the whole session, which AuCaM enforces. mode: one for every round."""
        self.name = name
        self.workdir = pathlib.Path(workdir).resolve()
        self.table = load_table(table)
        self.rules = load_mode(mode)
        self.spending = {k: v for k, v in (spending or {}).items() if v}
        self.policy_interval_s, self.summary_path = policy_interval_s, summary_path
        self.book = ledger.Ledger(self.workdir)
        self.switch = stopper.Switch()
        self.broker = calls.Broker(self.switch, name)
        self.policy = RoundPolicy()
        self.controller = SessionController(self.book, self.broker, self.policy)
        self.outcome = None
        self.dead = threading.Event()          # AuCaM's campaign is over
        self._round_switch = None              # the stop switch of the running round
        runlog.start(self.workdir)
        runlog.write("run_start", name=name, mode=self.rules.name, rules=vars(self.rules), table=self.table,
                     spending=self.spending)

    # ---- the campaign ----
    def run(self, drive):
        """Run AuCaM's campaign on this thread and drive(self) on another. Returns what drive returned."""
        done = {}

        def work():
            try:
                done["value"] = drive(self)
            except BaseException as e:          # raised again on the main thread
                done["error"] = e
            finally:
                self.controller.finished = True

        session_thread = threading.Thread(target=work, daemon=True)
        X._BROKERS[self.name] = self.broker
        try:
            spec = X.build_spec(self.controller, self.table, name=self.name, rules=self.rules,
                                spending=self.spending, policy=self.policy,
                                policy_interval_s=self.policy_interval_s, summary_path=self.summary_path)
            session_thread.start()
            with X.asyncflow_dir(self.workdir / "asyncflow"):
                self.outcome = asyncio.run(self._campaign(spec))
        finally:
            self.dead.set()
            self.broker.close("the campaign is over")     # no workflow will make another call
            X._BROKERS.pop(self.name, None)
        session_thread.join()                   # it may still be writing its summary
        if "error" in done:
            raise done["error"]
        return done.get("value")

    async def _campaign(self, spec):
        try:
            outcome = await CampaignManager(install_signal_handlers=False).run(spec)
            switch = self._round_switch          # AuCaM can end while stage threads still run: the grace period
            if switch is not None and switch.busy:
                switch.arm("the campaign is over", self.table["rounds"]["stop_grace_s"])
                deadline = time.time() + self.table["rounds"]["stop_grace_s"] + 30
                while switch.busy and time.time() < deadline:
                    await asyncio.sleep(0.5)
            return outcome
        except BaseException:                    # Ctrl+C or a crash: nothing is waited for
            for switch in (self.switch, self._round_switch):
                if switch is not None:
                    switch.stop_now("interrupted")
            self.broker.close("interrupted")
            raise

    # ---- for the session thread ----
    @contextlib.contextmanager
    def model_calls(self, stage, round_no):
        """llm.complete() on this thread inside the block runs as an AuCaM workflow, filed under (round_no, stage)."""
        with runlog.about(round=round_no, stage=stage), calls.through(self.broker, row=(round_no, stage, "", 0)):
            yield

    def spent(self):
        """What AuCaM has charged the session so far (waits a poll or two, so the last calls are in it)."""
        return dict((self._fresh_view() or {}).get("spent") or {})

    def _fresh_view(self):
        """Wait for AuCaM's next polls, so the charges of the last workflows are in the figures."""
        start, deadline = self.controller.polls, time.time() + 3 * self.policy_interval_s + 2
        while self.controller.polls < start + 2 and not self.dead.is_set() and time.time() < deadline:
            time.sleep(0.1)
        return self.controller.view

    def run_round(self, jobs, *, workdir, name, table=None, spending=None, echo=False, user_feed=None,
                  variant_planner=None, round_info=None, first_hints=None, paused=None):
        """One round over `jobs` in this campaign; returns an exec_campaign.CampaignRun. The arguments are
        exec_campaign.run_campaign_sync's. spending: this round's limits (a share of the session's). round_info:
        a session's round (campaign_controller.RoundInfo). paused: the threading.Event that is set while the user has
        the session paused."""
        if self.dead.is_set():
            raise RuntimeError("AuCaM's campaign is over: no further round can run in it")
        table = load_table(self.table if table is None else table)
        round_no = round_info.number if round_info is not None else 1
        board = CancelBoard()
        controller = StageController(jobs, mode=self.rules, table=table, workdir=workdir, board=board, name=name,
                                     spending=spending, echo=echo, variant_planner=variant_planner,
                                     round_info=round_info, first_hints=first_hints)
        controller.broker = self.broker
        if paused is not None:
            controller.paused = paused
        controller.costs.ledger = self.book
        switch = self._round_switch = controller.switch
        grace_s = table["rounds"]["stop_grace_s"]
        X._RUNS[name] = {"board": board, "run_id": name, "event": controller._event, "on_cpu": controller.on_cpu,
                         "switch": switch, "broker": self.broker, "limits": table["limits"], "grace_s": grace_s,
                         "claims": table["claims"], "round": round_no}
        self.broker.switch = switch          # a model call asked for during the round stops with the round
        if controller.rules.launch_scheduler == "llm":
            controller.scheduler = policy = LLMStartPolicy(controller)
        else:
            policy = GpuUsagePolicy(controller)
        if user_feed is not None:
            controller.user_feed = user_feed
            also = ", or any other message to the cloud model," if controller.rules.operator_messages else ""
            controller._event(f"you can type stop (or q), pause or resume{also} at any time and press Enter")

        with X._llm_control_env(controller.rules.gpu_solve_handling == "llm"):
            # live_view.py: where this round's session is, and the limits of the round
            (controller.workdir / "run.json").write_text(json.dumps(
                {"run_id": name, "session": str(self.workdir), "round": round_no,
                 "spending": controller.costs.limits}))
            self.controller.start_round(controller, policy)
            try:
                while not self.controller.round_done.wait(0.5):
                    if self.dead.is_set():
                        break
            finally:
                _wait_for_stages(switch, grace_s)
                switch.stop_now()                   # whatever is left, such as a dropped planner call
                X._RUNS.pop(name, None)
                self.broker.switch = self.switch
                controller.shutdown()

        controller.costs.observe(self._fresh_view())
        spent = controller.costs.spent()
        cloud_usd = ledger.total([r for r in self.book.rows(round=round_no)      # this round's stages and controller
                                  if r["stage"] not in ("plan", "evolution")])["usd"]
        exit_reason = self.outcome.exit_reason if self.dead.is_set() and self.outcome else "controller_terminate"
        unfinished = not controller.all_terminal()
        if unfinished:
            controller.close_unfinished(exit_reason)
        end_reason = X._end_reason(controller, exit_reason, unfinished)
        shown = controller.costs.limits or ("cpu_hours", "gpu_hours", "usd")
        word = "round" if round_info is not None else "campaign"
        controller._event(f"AuCaM: {word} over ({end_reason}; spent "
                          f"{ {k: round(spent.get(k, 0), 4) for k in shown} }; cloud ${cloud_usd:.4f})")
        designs = controller.designs
        return X.CampaignRun(outcome=self.outcome, results={d: s.result for d, s in designs.items()},
                             stages={d: list(s.records) for d, s in designs.items()},
                             decisions=list(controller.decisions), controller=controller,
                             dispositions={d: s.disposition for d, s in designs.items()},
                             remaining=controller.costs.remaining(spent), end_reason=end_reason,
                             fallbacks=controller.fallbacks)
