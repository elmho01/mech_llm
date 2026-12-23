"""A session on AuCaM: every round is its own AuCaM campaign, built from the settings as they are when it starts.

    campaign = LiveCampaign(name="campaign_llm_...", workdir=folder, table=table, spending=limits)
    campaign.run(drive)                       # calls drive(campaign) on this thread

    inside drive(campaign):
        with campaign.model_calls("plan", 1): ...   # plain model calls between rounds, booked in the ledger
        run = campaign.run_round(jobs, workdir=..., name=..., ...)   # one AuCaM campaign; an exec_campaign.CampaignRun
        campaign.spent()                      # what the session has been charged so far, from the ledger

Between rounds nothing runs on AuCaM: the plan and the evolution agent's calls are made directly (model_calls) and
their cost is booked in the ledger like any other. A round's limits are what is left of the session's (session.py
round_share), and AuCaM enforces them for the round. Because each round is a new campaign, a settings change the
user approves between rounds holds from the next one with no special handling.

What lives where:
  LiveCampaign.run_round   builds a round's controller, scheduling policy and CampaignSpec, runs the campaign,
                           gives stages that outlive it the grace period, and returns the CampaignRun
  LiveCampaign.model_calls the plain model calls between rounds
  ledger.py                the books: every AuCaM result and every plain call, one row each
"""
import asyncio
import contextlib
import json
import pathlib
import threading
import time

from aucam import CampaignManager
from aucam.scheduler import FIFOSchedulingPolicy

from campaign import exec_campaign as X
from campaign import ledger
from controller.campaign_controller import StageController
from controller.mode_rules import load_mode
from controller.start_policy import LLMStartPolicy
from core import meter, runlog
from core.value_table import load_table

DRAIN_EXTRA_S = 30        # past the grace period, how long a stage thread may still take to leave


async def _drain(switch, grace_s):
    """A round can end while stage threads still run: they get the grace period and are then stopped."""
    if switch.busy:
        switch.arm("the round is over", grace_s)
    deadline = time.time() + grace_s + DRAIN_EXTRA_S
    while switch.busy and time.time() < deadline:
        await asyncio.sleep(0.5)


class LiveCampaign:
    def __init__(self, *, name, workdir, table=None, mode="rules", spending=None, policy_interval_s=1.0,
                 summary_path=None):
        """spending: the limits of the whole session. mode: one for every round."""
        self.name = name
        self.workdir = pathlib.Path(workdir).resolve()
        self.table = load_table(table)
        self.rules = load_mode(mode)
        self.spending = {k: v for k, v in (spending or {}).items() if v}
        self.policy_interval_s, self.summary_path = policy_interval_s, summary_path
        self.book = ledger.Ledger(self.workdir)
        self.outcome = None                    # the AuCaM outcome of the last round
        self.dead = threading.Event()          # set when run() is over
        runlog.start(self.workdir)
        runlog.write("run_start", name=name, mode=self.rules.name, rules=vars(self.rules), table=self.table,
                     spending=self.spending)

    def run(self, drive):
        """Call drive(self) and return what it returns. (A campaign belongs to a round, not to this.)"""
        try:
            return drive(self)
        finally:
            self.dead.set()

    # ---- between rounds ----
    @contextlib.contextmanager
    def model_calls(self, stage, round_no):
        """llm.complete() on this thread inside the block is a plain call, counted by a meter and booked in the
        ledger under (round_no, stage)."""
        used, started = meter.Meter(), time.time()
        token = meter.CURRENT.set(used)
        try:
            with runlog.about(round=round_no, stage=stage):
                yield
        finally:
            meter.CURRENT.reset(token)
            self.book.book((round_no, stage, "", 0), used.totals(), time.time() - started)

    def spent(self):
        """What the session has been charged so far, in the dimensions of a spending limit."""
        return ledger.spending(self.book.rows())

    # ---- a round ----
    def run_round(self, jobs, *, workdir, name, table=None, spending=None, echo=False, user_feed=None,
                  variant_planner=None, round_info=None, first_hints=None, paused=None):
        """One round over `jobs`, as its own AuCaM campaign; returns an exec_campaign.CampaignRun. The arguments are
        exec_campaign.run_campaign_sync's. spending: this round's limits. round_info: campaign_controller.RoundInfo.
        paused: the threading.Event that is set while the user has the session paused."""
        table = load_table(self.table if table is None else table)
        round_no = round_info.number if round_info is not None else 1
        controller = StageController(jobs, mode=self.rules, table=table, workdir=workdir, name=name,
                                     spending=spending, echo=echo, variant_planner=variant_planner,
                                     round_info=round_info, first_hints=first_hints)
        table = controller.table            # with what the mode puts over it (value_table.for_mode)
        controller.costs.ledger = self.book
        if paused is not None:
            controller.paused = paused
        self._listen(controller, user_feed)
        # live_view.py: where this round's session is, and the limits of the round
        (controller.workdir / "run.json").write_text(json.dumps(
            {"run_id": name, "session": str(self.workdir), "round": round_no, "spending": controller.costs.limits}))
        X.register_round(name, controller, table, round_no)
        try:
            self.outcome = asyncio.run(self._campaign(controller, table, name, spending))
        finally:
            controller.switch.stop_now()                # whatever is left, such as a dropped planner call
            X.unregister_round(name)
            controller.shutdown()
        return self._result(controller, round_no, round_info is not None)

    def _listen(self, controller, user_feed):
        """The lines you type go to the controller."""
        if user_feed is None:
            return
        controller.user_feed = user_feed
        also = ", or any other message to the cloud model," if controller.rules.operator_messages else ""
        controller._event(f"you can type stop (or q), pause or resume{also} at any time and press Enter")

    async def _campaign(self, controller, table, name, spending):
        """AuCaM's campaign of one round."""
        policy = LLMStartPolicy(controller) if self.rules.launch_scheduler == "llm" else FIFOSchedulingPolicy()
        spec = X.build_spec(controller, table, name=name, rules=self.rules,
                            spending={k: v for k, v in (spending or {}).items() if v}, policy=policy,
                            policy_interval_s=self.policy_interval_s, summary_path=self.summary_path)
        try:
            with X.asyncflow_dir(self.workdir / "asyncflow"):
                outcome = await CampaignManager(install_signal_handlers=False).run(spec)
            controller.broker.close("the round is over")      # no workflow will make another call
            await _drain(controller.switch, table["rounds"]["stop_grace_s"])
            return outcome
        except BaseException:                    # Ctrl+C or a crash: nothing is waited for
            controller.switch.stop_now("interrupted")
            controller.broker.close("interrupted")
            raise

    def _result(self, controller, round_no, is_round):
        """What the round did: its designs, and what it was charged (from the ledger)."""
        own = [r for r in self.book.rows(round=round_no) if r["stage"] not in ("plan", "evolution")]
        spent = ledger.spending(own)
        unfinished = not controller.all_terminal()
        exit_reason = self.outcome.exit_reason
        if unfinished:
            controller.close_unfinished(exit_reason)
        end_reason = X._end_reason(controller, exit_reason, unfinished)
        shown = controller.costs.limits or ("cpu_hours", "gpu_hours", "usd")
        controller._event(f"AuCaM: {'round' if is_round else 'campaign'} over ({end_reason}; spent "
                          f"{ {k: round(spent.get(k, 0), 4) for k in shown} })")
        designs = controller.designs
        return X.CampaignRun(outcome=self.outcome, results={d: s.result for d, s in designs.items()},
                             stages={d: list(s.records) for d, s in designs.items()},
                             decisions=list(controller.decisions), controller=controller,
                             dispositions={d: s.disposition for d, s in designs.items()},
                             remaining=controller.costs.remaining(spent), end_reason=end_reason,
                             fallbacks=controller.fallbacks)
