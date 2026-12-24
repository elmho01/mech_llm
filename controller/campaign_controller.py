"""The controller of a campaign: launches the stages of every design and decides what follows each stage.

Flow. Every job starts with a `design` launch. When a stage ends the controller reads its StageRecord and queues
the next launch:

  design success  -> `setup` (HIGH priority, so finished designs move on first)
  setup success   -> `solve` (HIGH priority)
  solve success   -> after_solve: keep the design, or a decision point for the model
  any failure     -> after_failure: stop, rules (rerun with a hint or stop, see failure_rules.py), or the model

Modes. What each mode does is its column of settings/modes.csv, read into self.rules (mode_rules.ModeRules);
settings/modes.md explains every rule. Nothing here compares mode names: every branch reads a
key of self.rules. In short: static launches only; rules reruns with a hint inside a cap; mixed lets the model
decide inside the caps while code starts the launches; llm gives the model full control, including what starts
and when, without the caps.

When cloud_controller is on, a cloud model (role "controller") decides at the decision points; code builds the
snapshot it reads, validates every action it returns (controller_llm.validate_actions) and applies the valid ones.
Actions of the model: keep, rerun, refine (solve again with other settings, no model call), launch_variant
(fresh: a new try at the same brief; from_parent: a fix of a solved design), cancel, and stop (only when the
operator typed a message that asks for it). The campaign then ends when `goal.feasible_designs` designs meet every
limit or compute runs out, which is why such a mode needs a `spending` budget; its key "usd" caps the cloud spend
of the controller itself. If every design has finished, the goal is not met, budget remains and the model offers
nothing, the campaign ends with end_reason "no_further_work".

Model calls run on a worker thread and decide() collects the answer on a later poll, so the campaign never waits
on the network. A call that is late, fails, is refused or is not valid JSON is dropped and replaced by a
fallback (no_answer_on_failure: the rules' action, or the run left unchanged; a solve is kept). All controller
state is touched only on the event-loop thread.

Operator messages (user_feed): every line typed in the terminal goes to the model at once (decision point "user").

Fresh variants: with a variant_planner, a "fresh" launch_variant without a parent_id first asks the planner for a
new design (intent, CAD prompt, setup prompt) on a worker thread; the requirements stay the campaign's. A late,
failed or invalid answer adds no variant, and after plan_failure_cap failures in a row fresh variants are
refused. Without a variant_planner a fresh variant copies the first job.

Rounds (a session, session.py). With round_info the controller belongs to one round, which is its own AuCaM
campaign (live_campaign.py). The mode's round_end list says what may end it early: "budget_share" (the round's
budget is nearly used up) and "llm" (the model's end_round action). Failures never end a round: a design with
rounds.design_failure_limit failure events (a failed stage, or a solve that misses a limit; counted for the whole
life of the design, even if a redesign then succeeds) gets no further launches and ends with its best solve (_advance).
Queued stages of an ended round are dropped.
While a round can end early the model is shown how it is going (_round_state), and what the round before it
concluded. In a mode where only the model ends a round, rounds.round_check_every also has it asked outright
(_ask_round_check).

Ending. Whatever ends the campaign, stages still running get rounds.stop_grace_s seconds; one that finishes in that
time is kept, the others are then stopped (self.switch, processes.py). "stop" or "q" typed in the terminal ends the
campaign at once, in every mode, without asking the model.

Cancelling one design: cancel_reason(design_id) tells a stage that has not started yet that it must not (the stage
functions ask once, before they start), and a running stage of a discarded design is sent AuCaM's CANCEL decision
(it keeps rounds.stop_grace_s seconds to finish). Pause: while the session is paused every running stage is sent
PAUSE and, when it resumes, RESUME (_stage_signals); a paused stage finishes its work but reports nothing.

Logs, in <workdir>: decisions.jsonl (every decision with the snapshot it was made from), decisions.txt and
events.txt (plain language), controller/NNN_<kind>.json (the full model snapshot and reply of each call).
"""
import concurrent.futures
import json
import pathlib
import queue
import re
import threading
import time
from dataclasses import dataclass, field

from controller import controller_llm as C
from core import llm
from aucam import CampaignController, CampaignDecision, LaunchPriority, LaunchRequest, PolicyResult
from agents.setup_llm import MESH_NUMBERS, MESH_RANGES
from campaign.budget import Budget
from controller.campaign_log import check_lines, narrate, parts, simple_lines, stage_word
from controller.controller_calls import ModelCalls
from controller.failure_rules import Action, read_script, rules_action
from controller.mode_rules import load_mode, mode_names
from core.schemas import JobSpec, ResultRecord, RunSettings, StageRecord
from campaign import calls
from core import files
from core import runlog
from core import processes
from core import scoring
from stages.launch import (PREVIOUS, RESULT_STAGE, design_hint, finalize_result, length_hint, retry_prompt,
                           setup_hint)
from core.value_table import STAGES, cpu_threads, for_mode, load_table, local_model_limit

MODES = mode_names()            # the columns of settings/modes.csv
# llm mode: a result near a limit is confirmed when two solves agree on every limit and the finer has CONFIRM_NODE_RATIO
# times the nodes. After UNCONFIRMED_REFINE_CAP re-solves without this it stays unconfirmed.
CONFIRM_NODE_RATIO = 1.5
UNCONFIRMED_REFINE_CAP = 2
MESH_SETTINGS = MESH_NUMBERS + ("fidelity", "max_nodes")            # changing one of these means another mesh


STOP_WORDS = ("stop", "q")       # typed in the terminal: end the campaign, no model call
DISCARD_LINE = re.compile(r"discard\s+(?:design\s+)?(\S+)", re.I)    # typed or sent by the live view: "discard design <id>"

# the reason the campaign or round ended -> who ended the designs it cut off, and why (ended.json, the live view)
ENDED_BY = {"requirements_met": ("code", "the design goal was met"),
            "llm_end_round": ("LLM", "it ended the round"),
            "compute_exhausted": ("code", "the budget was used up"),
            "stopped_by_user": ("you", "you stopped the campaign"),
            "no_further_work": ("code", "there was nothing left to try")}
DECIDERS = {"llm": "LLM", "rules": "rules", "code": "code"}


# ---------------- decisions and state ----------------
@dataclass(frozen=True)
class RoundInfo:
    """Which round of a session this campaign is."""
    number: int
    of: int                    # rounds.max_rounds
    feedback: str = ""         # what the round before concluded and sent to the planner ("": none)


@dataclass
class DesignState:
    job: JobSpec
    launches: dict = field(default_factory=lambda: {s: 0 for s in STAGES})
    reruns: int = 0
    rule_fixed: set = field(default_factory=set)         # stages the rules have fixed (routine_failures_to_rules)
    closer: tuple | None = None                          # (who, why) of the last decision on this design
    records: list = field(default_factory=list)          # StageRecords, oldest first
    design: StageRecord | None = None                    # the valid design the next setup works on
    setup: StageRecord | None = None                     # the accepted face choice the next solve uses
    failed_shas: set = field(default_factory=set)        # scripts that led to a rerun
    failed_choices: list = field(default_factory=list)   # face choices that failed a solve, on the current design
    last_failure: ResultRecord | None = None
    local_tokens: int = 0
    result: ResultRecord | None = None
    terminal: bool = False
    # with the cloud controller (cloud_controller in settings/modes.csv)
    inflight: str | None = None          # the stage of the launch that is queued or running for this design
    awaiting: dict | None = None         # the controller call that decides this design now
    refines: int = 0
    refining: bool = False               # a refine solve is in flight: if it fails the best solve stands
    refine_fidelity: str | None = None   # the level that refine solve was asked at
    finer_failed: bool = False           # a solve finer than the best one failed: the best one stands as it is
    best_solve: StageRecord | None = None    # the solve record of the best fidelity so far (the latest at a tie)
    cancelled: bool = False              # cancel or campaign end asked while a launch was in flight
    discarded: bool = False
    failure_events: int = 0              # failed stages and solves that missed a limit, all of this design's life
    disposition: str | None = None       # kept, failed, cancelled, discarded
    parent: str | None = None            # launch_variant from_parent: the design this one fixes
    launch_hint: str | None = None       # what its first CAD launch was told; a retry is told it again
    node_floor: int | None = None        # a refine failed on the mesh node limit at this max_nodes: more is needed
    failed_resolve: dict | None = None   # refines that failed since the last good solve: how often, and the last one
    remeshing: bool = False              # the setup in flight only meshes the same faces again


def _priority(name):
    if name == "high":
        return LaunchPriority.HIGH
    if name == "low":
        return getattr(LaunchPriority, "LOW", LaunchPriority.NORMAL)
    return LaunchPriority.NORMAL


def call_requests(broker):
    """The model calls asked for since the last poll, as the launches AuCaM makes of them (calls.py)."""
    return [LaunchRequest.make(r.type, LaunchPriority.CRITICAL, requester=f"model_call.{r.role}",
                               context={"campaign": broker.name, "call_id": r.id},
                               spending_limit=dict(r.limit), resources=dict(r.resources))
            for r in broker.take_new()]


def aucam_cancel_reason(result):
    """Why AuCaM cancelled the workflow of this WorkflowResult, in words; "" when it did not."""
    if result.returncode != -1:
        return ""
    spent = result.spent or {}
    if result.over_budget:
        past = [f"{k} {spent[k]:.4g} used, limit {v:.4g}" for k, v in (result.spending_limit or {}).items()
                if spent.get(k, 0) > v]
        return "it went past its spending limit" + (f" ({'; '.join(past)})" if past else "")
    if result.over_resources:
        return "it used more than the resources it was given"
    return "the campaign's budget ran out or it was ending"


def _fix_order(call):
    """The ids of the fix candidates the model was shown at this call, closest first."""
    return [x["design"] for x in (call.get("snapshot") or {}).get("fix_candidates") or []]


class StageController(ModelCalls, CampaignController):
    """Launches the stages of every design and decides what follows each stage. See the module docstring."""

    def __init__(self, jobs, *, mode="rules", table=None, workdir="runs/campaigns", name="exec",
                 spending=None, echo=False, variant_planner=None, round_info=None, first_hints=None):
        """mode: a mode name (a column of settings/modes.csv) or a mode_rules.ModeRules.
        round_info: the RoundInfo of a session's round (None: a campaign on its own). first_hints: design_id -> the
        hint of its first CAD launch (a design that starts from an earlier round's script)."""
        super().__init__(launch=[])
        self.rules = load_mode(mode)            # everything this mode does differently: settings/modes.md
        if len({j.design_id for j in jobs}) != len(jobs):
            raise ValueError("two jobs have the same design_id")
        self.mode, self.campaign_name = self.rules.name, name
        self.echo, self.t0 = echo, time.time()
        self.table = for_mode(load_table(table), self.rules)
        self.settings = RunSettings.model_validate(self.table["settings"])
        if self.rules.setup_prepares:
            self.settings = self.settings.model_copy(update={"setup_prepares": True})
        if self.rules.cad_review == "off":      # no picture review, so no rebuild from it
            self.settings = self.settings.model_copy(update={"cad_review_rounds": 0})
        self.cfg, self.goal, self.bounds = self.table["controller"], self.table["goal"], self.table["bounds"]
        if self.rules.cad_review != "llm":      # a rule in this mode (value table): not offered to the model
            self.bounds = {k: v for k, v in self.bounds.items() if k != "cad_review_rounds"}
        if self.rules.setup_prepares:           # the mesh numbers the model may set, in place of fidelity
            self.bounds = {**self.bounds, **{k: list(MESH_RANGES[k]) for k in MESH_NUMBERS}}
        self.round_no = round_info.number if round_info is not None else 1
        self.costs = Budget(spending, round_no=self.round_no)      # live_campaign gives it the ledger, which it also files in
        self.workdir = pathlib.Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)

        # the round of a session, and what may end it early
        self.round = round_info
        self.round_triggers = self.rules.round_end if round_info is not None else ()
        self.first_hints = dict(first_hints or {})

        # designs and launches
        self.designs = {j.design_id: DesignState(job=j, parent=j.parent_ids[0] if j.parent_ids else None,
                                                 launch_hint=self.first_hints.get(j.design_id))
                        for j in jobs}
        self.pending: list[LaunchRequest] = []
        self.pending_ids: list[tuple] = []      # (design_id, stage) of each pending request
        self.signatures = set()                 # launches already made: an identical one is refused
        self.to_cancel = set()                  # design ids whose running stage gets AuCaM's CANCEL (_discard)
        self.paused_ids = set()                 # workflow ids that were sent PAUSE and not RESUME yet
        self.variant_n = 0                      # variants added so far, for their seeds

        # the campaign's state
        self.started = False
        self.ended = False
        self.end_reason = None
        self.paused = threading.Event()     # set while you have it paused (session.Keyboard)
        self.was_paused = False
        self.switch = processes.Switch()      # armed by _end
        self.broker = calls.Broker(self.switch, name)     # model calls waiting to become workflows (calls.py)
        self.decisions: list[dict] = []
        self.lost = 0                           # completions that matched no design

        # model calls (cloud_controller)
        self.pool = None
        self.ready = self.rules.first_launch_settings != "llm"    # else wait for the start call's settings
        self.defaults = {}                      # stage -> settings the start call chose (first_launch_settings llm)
        self.calls = []                         # controller calls in flight
        self.start_call = self.idle_call = self.user_call = self.round_call = None
        self.next_round_check = self.table["rounds"]["round_check_every"]    # failed designs at the next question
        self.last_idle = 0.0
        self.n_calls = 0
        self.fallbacks = 0

        # operator messages
        self.user_feed = queue.Queue()          # the operator's typed lines, filled by session.Keyboard
        self.user_pending, self.user_notes = [], []

        # fresh variants written by the planner: (history, advice) -> PlanItem
        self.variant_planner = variant_planner
        self.n_plans = 0
        self.plan_failures = 0                  # in a row

        if jobs:    # what the designs are scored against; the goal check of a session's round needs it in every mode
            self.limits = C.limits_from_job(jobs[0])
            self.priorities = jobs[0].requirements.priorities.model_dump()
        if self.rules.cloud_controller:
            self._init_llm_mode(jobs)

    def _init_llm_mode(self, jobs):
        """What the model-driven modes need: one brief and its limits, and a pool for the model calls."""
        if not jobs:
            raise ValueError("no jobs")
        if not self.costs.limits:
            raise ValueError(f"mode {self.mode!r} needs a spending budget: the campaign ends on requirements met "
                             "or compute out, so compute must have a limit")
        if len({j.requirements.model_dump_json() for j in jobs}) > 1:
            raise ValueError("the LLM controller scores one brief per campaign, and the jobs' requirements differ: "
                             "run one campaign per request")
        self.template = jobs[0]
        self.brief = C.brief_from_job(jobs[0])
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="controller")

    def shutdown(self):
        """Release the worker threads. A call still waiting on the network ends at its own time limit."""
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)

    # ---- launching ----
    def _rules_step(self, st, stage):
        """The temperature step of a rerun (rerun_temperature_step in settings/modes.csv): a little higher per rerun."""
        if not st.reruns or stage == "solve":
            return {}
        step = self.table["rerun"]
        if stage == "setup":
            t = self.settings.setup_temperature + step["setup_temperature_step"] * st.reruns
            return {"setup_temperature": round(min(t, 1.0), 3)}
        t = self.settings.design_temperature + step["design_temperature_step"] * st.reruns
        return {"design_temperature": round(min(t, 1.0), 3)}

    def _settings_for(self, st, stage, overrides=None):
        """The run settings of one launch: the table's, then the rerun step (rerun_temperature_step
        after_any_rerun) or the start call's defaults (first_launch_settings llm), then the launch's own overrides."""
        upd = {}
        if self.rules.rerun_temperature_step == "after_any_rerun":
            upd.update(self._rules_step(st, stage))
        upd.update(self.defaults.get(stage, {}))
        upd.update(overrides or {})
        if not upd:
            return self.settings
        return RunSettings.model_validate({**self.settings.model_dump(), **upd})

    def _request(self, st, stage, hint=None, priority=LaunchPriority.NORMAL, overrides=None, reuse=None):
        """reuse: a stage record whose faces this setup keeps, to mesh them again."""
        settings = self._settings_for(st, stage, overrides)
        most = cpu_threads(self.table)          # a claim over the capacity would never start
        if settings.solver_threads > most:
            settings = settings.model_copy(update={"solver_threads": most})
        st.launches[stage] += 1
        st.inflight = stage
        self.signatures.add(C.launch_signature(st.job.design_id, stage, settings.model_dump(), hint))
        ctx = {"campaign": self.campaign_name, "design_id": st.job.design_id, "stage": stage,
               "job": st.job.model_dump(mode="json"), "settings": settings.model_dump(),
               "hint": hint, "workdir": str(self.workdir), "launch_no": st.launches[stage],
               "requested_at": time.time(),
               "try_dir": st.design.try_dir if stage != "design" and st.design else None}
        if stage == "solve":
            s = st.setup
            ctx.update(choice=s.choice, setup_dir=s.setup_dir, view_path=s.view_path, setup_warnings=s.warnings,
                       try_dir=s.try_dir or ctx["try_dir"])
        elif reuse is not None:
            first = self._setup_of(st, reuse)
            ctx.update(choice=reuse.choice, try_dir=reuse.try_dir, view_path=first.view_path,
                       setup_warnings=first.warnings)
        resources = dict(self.table["claims"][stage])      # design and setup claim the GPU their local model uses
        if stage == "solve":
            resources["cpus"] = settings.solver_threads        # a solve claims the threads it runs with
        elif reuse is not None and not (self.rules.setup_prepares and llm.role_settings(
                "setup_check", settings.profile)["placement"] == "local"):
            resources.pop("gpus", None)                        # it only meshes: no local model call
        return LaunchRequest.make(stage, priority, context=ctx, requester=f"controller.{self.mode}",
                                  spending_limit=dict(self.table["limits"][stage]),
                                  resources=resources)

    def _queue(self, st, stage, **kw):
        self.pending.append(self._request(st, stage, **kw))
        self.pending_ids.append((st.job.design_id, stage))

    def decide(self, obs):
        """AuCaM's poll: collect model answers, hand over the queued launches and model calls, and say whether
        to end."""
        result = PolicyResult()
        self.costs.observe((obs or {}).get("budget"))      # AuCaM's ledger: what has_room() reads
        if self.costs.ledger is not None and (obs or {}).get("budget") is not None:
            self.costs.ledger.budget(obs["budget"])        # for live_view.py
        self._pause_check()
        self._stage_signals(obs or {}, result)
        if self.rules.cloud_controller:
            self._collect()
            self._round_check()
            self._begin()
            if self.ready and not self.started and not self.ended:
                self._launch_all_designs(result)
            self._user_check()
            if not self.holding():           # nothing new is asked for while paused
                self._ask_round_check()      # before _idle_check: a question in flight keeps the round open
                self._idle_check()
        else:
            if not self.started:
                self._launch_all_designs(result)
            self._user_check()
            self._round_check()
        if not self.holding():               # a paused session starts nothing new: the launches wait for resume
            result.launch_requests += self.pending
            self.pending = []
            self.pending_ids = []
        result.launch_requests += call_requests(self.broker)     # every model call asked for becomes a workflow
        result.terminate = self.is_goal_reached()
        return result

    def _stage_signals(self, obs, result):
        """AuCaM decisions for the running stages: CANCEL for a discarded design's, and PAUSE / RESUME for all of
        them while the session is paused (model calls cannot pause: they are short and finish)."""
        stages = {w for w, t in (obs.get("wf_types") or {}).items() if t in STAGES}
        for w, report in (obs.get("live_reports") or {}).items():
            if w in stages and isinstance(report.score, dict) and report.score.get("design_id") in self.to_cancel:
                result.decisions[w] = CampaignDecision.CANCEL
        self.paused_ids &= stages                          # a finished stage is forgotten
        if self.holding():
            for w in stages - self.paused_ids:
                result.decisions.setdefault(w, CampaignDecision.PAUSE)
                self.paused_ids.add(w)
        else:
            for w in self.paused_ids:
                result.decisions.setdefault(w, CampaignDecision.RESUME)
            self.paused_ids = set()

    def cancel_reason(self, design_id):
        """Why a stage of this design must not run (the stage functions ask once, before they start): the campaign
        has ended, or the design was discarded or cancelled. None: it may."""
        st = self.designs.get(design_id)
        if self.ended:
            return f"campaign ended: {self.end_reason}"
        return "cancel requested" if st is not None and (st.discarded or st.cancelled) else None

    def holding(self):
        """Paused: every stage is sent AuCaM's PAUSE (_stage_signals). A campaign that has ended is never held, so
        that it can close."""
        return self.paused.is_set() and not self.ended

    def _pause_check(self):
        paused = self.holding()
        if paused != self.was_paused and not self.ended:
            self.was_paused = paused
            self._both("paused: AuCaM holds every stage's reports until you resume" if paused
                       else "resumed")

    def _launch_all_designs(self, result):
        """The first launch of every design: its CAD creation."""
        self.started = True
        result.launch_requests += [self._request(st, "design", hint=self.first_hints.get(d))
                                   for d, st in self.designs.items()]
        self._event([f"queued {d} for CAD creation" + (f" (a fix of {st.parent})" if st.parent else "")
                     for d, st in self.designs.items()])

    # ---- the end of a round ----
    def _failed_designs(self):
        """The designs that finished without a simulation, or whose result misses a limit, and why. Designs the end
        of the campaign cut off do not count."""
        out = []
        for did, st in self.designs.items():
            if not st.terminal or st.result is None:
                continue
            if st.result.status == "success":
                report = scoring.check(st.result.metrics.model_dump(), C.limits_from_job(st.job), None)
                missed = [c["metric"] for c in report["limits"] if not c["ok"]]
                if missed:
                    out.append({"design": did, "misses": missed})
            elif st.result.status == "failed" or st.discarded:
                out.append({"design": did, "stage": st.result.stage, "reason": st.result.reason or ("discarded" if st.discarded else "failed")})
        return out

    def _round_failures(self):
        return len(self._failed_designs())

    def _round_check(self):
        """The budget of the round is nearly used up (AuCaM enforces the hours; this also covers the dollars)."""
        if not self.ended and "budget_share" in self.round_triggers and not self.costs.has_room():
            self._end("compute_exhausted")

    def _may_end_round(self):
        """May the model end the round now? Only with a result or a failure to judge."""
        return "llm" in self.round_triggers and any(
            d.terminal or d.best_solve is not None or d.last_failure is not None for d in self.designs.values())

    def _round_state(self):
        """The round as the controller model is shown it."""
        if self.round is None:
            return None
        out = {"number": self.round.number, "of": self.round.of}
        if self.round_triggers:                 # the round can end early, so how it is going is told
            designs = self.designs.values()
            out.update(designs_finished=sum(st.terminal and st.result is not None for st in designs),
                       failed_or_missed=self._round_failures(),
                       launches=sum(sum(st.launches.values()) for st in designs),
                       failed_launches=sum(r.status == "failed" for st in designs for r in st.records))
            out["design_failure_limit"] = self.table["rounds"]["design_failure_limit"]
        if self.round.feedback:
            out["previous_round_feedback"] = self.round.feedback
        return out

    def _ask_round_check(self):
        """A mode where the model ends a round (round_end "llm"): after every
        rounds.round_check_every failed or missed designs (0: never) it is asked outright whether to end this one.
        Code only decides when to ask; the answer decides."""
        every = self.table["rounds"]["round_check_every"]
        if (not every or self.ended or not self.started or self.round_call is not None
                or "llm" not in self.round_triggers
                or self.round.number >= self.round.of):        # after the last round nothing follows
            return
        failed = self._round_failures()
        if failed < self.next_round_check:
            return
        self.next_round_check = failed + every
        snap = self._snapshot(None, None, "round")
        del snap["legal"], snap["setting_bounds"]          # the answer is yes or no, not actions
        call, why = self._start_call("round", None, snap, C.RoundCheckIn)
        if call is None:
            self._event(f"LLM: could not be asked whether to end the round ({why})")
        else:
            self.round_call = call

    def _resolve_round(self, call, reply, err):
        """The model's answer to the round check. Without a usable answer the round goes on."""
        self.round_call = None
        if self.ended:
            return
        answer, perr = (None, err or "no reply") if reply is None else C.parse_round_check(reply.text)
        if answer is None:
            self.fallbacks += 1
            return self._log_llm(None, None, call, reply, err, f"fallback: {perr}", [], [],
                                 action=Action("continue", why="the round goes on"))
        end, why = answer
        call["raw"] = {"end_round": end, "why": why}
        self._log_llm(None, None, call, reply, err, "llm", [{"action": "end_round", "why": why}] if end else [], [],
                      action=None if end else Action("continue", why=f"go on: {why}" if why else "go on"))
        if end:
            self._end("llm_end_round")

    def all_terminal(self):
        return all(st.terminal for st in self.designs.values())

    def is_goal_reached(self):
        if self.rules.cloud_controller:          # ends on the goal, compute out or no further work (_end)
            return self.ended and self.all_terminal()
        return self.all_terminal()

    # ---- results ----
    def on_complete(self, result):
        super().on_complete(result)
        score = result.final_score if isinstance(result.final_score, dict) else {}
        if self.costs.ledger is not None:
            why = "the design was discarded" if score.get("design_id") in self.to_cancel else aucam_cancel_reason(result)
            self.costs.ledger.file(result, why)
        if result.workflow_type in (calls.LOCAL_CALL, calls.CLOUD_CALL):
            return                  # the caller has its reply through the broker; no design to advance
        st = self.designs.get(score.get("design_id"))
        if st is None:
            self.lost += 1
            return
        st.inflight = None
        if score.get("status") == "running" or not score.get("record_path"):
            # the workflow ended without its stage record: AuCaM cancelled it, or it crashed
            stage, why = score.get("stage"), aucam_cancel_reason(result)
            error = (f"AuCaM cancelled the {stage_word(stage)} of this design before it finished: {why}" if why else
                     f"the {stage} workflow ended without a stage record (returncode {result.returncode})")
            self._end_with(st, ResultRecord(
                design_id=st.job.design_id, round=st.job.round, status="failed",
                stage=RESULT_STAGE.get(stage, "design"), reason="cancelled_by_aucam" if why else "workflow_error",
                error=error), cancelled=bool(why))
            return
        try:
            rec = StageRecord.model_validate_json(pathlib.Path(score["record_path"]).read_text())
        except (OSError, ValueError) as e:
            self._end_with(st, ResultRecord(
                design_id=st.job.design_id, round=st.job.round, status="failed",
                stage=RESULT_STAGE.get(score.get("stage"), "design"),
                reason="workflow_error", error=f"stage record unreadable: {e!r}"[:1500]))
            return
        self._advance(st, rec)

    def _end_with(self, st, base, cancelled=False):
        """The design ends with `base` (AuCaM cancelled its stage, or it crashed): with the cloud controller, with
        its best solve if it has one."""
        st.last_failure = base
        st.closer = ("AuCaM", "it cancelled the stage") if cancelled else ("code", "the stage crashed")
        self._record_decision({"ts": round(time.time(), 3), "mode": self.mode, "design_id": st.job.design_id,
                               "after": None, "action": {"kind": "stop", "stage": None, "hint": False,
                                                         "why": base.error},
                               "decider": "AuCaM" if cancelled else "crash"})
        self._both(f"{base.error}; {st.job.design_id} is stopped" if cancelled else
                   f"stopped {st.job.design_id}: its {base.stage} workflow crashed before it wrote a stage record "
                   f"({str(base.error)[:200]}); nothing was decided")
        if st.refining:
            self._finer_solve_failed(st, st.refine_fidelity)
        if self.rules.cloud_controller or st.best_solve is not None:
            self._settle(st)
        else:
            self._finish(st, base)

    def _advance(self, st, rec):
        st.records.append(rec)
        st.local_tokens += rec.spend.local_tokens
        self._say(check_lines(st.job.design_id, rec))        # what the checks on this stage found
        self._event(f"AuCaM: {st.job.design_id} {stage_word(rec.stage)} finished ({rec.status}, "
                    f"{sum(rec.seconds.values()):.0f}s)")
        llm_mode = self.rules.cloud_controller
        if st.cancelled or self.ended:
            if rec.stage == "solve" and rec.status == "success":
                self._note_solve(st, rec)            # a simulation that finished is kept
            elif self.ended and rec.status == "failed" and rec.result:
                st.last_failure = ResultRecord.model_validate(rec.result)     # it did fail: say so in the result
            self._log(st, rec, Action("done", why="cancelled" if st.cancelled and not self.ended
                                      else f"campaign ended: {self.end_reason}"))
            return self._settle(st, rec)
        if rec.status == "cancelled":
            self._log(st, rec, Action("done", why="cancelled"))
            if st.refining:
                self._finer_solve_failed(st, st.refine_fidelity)
            if llm_mode or st.best_solve is not None:
                return self._settle(st, rec)
            return self._finish(st, ResultRecord.model_validate(rec.result))
        if self._failure_limit_hit(st, rec):
            return self._stop_design(st, rec)
        if rec.status == "failed":
            return self._failure(st, rec)
        {"design": self._design_succeeded, "setup": self._setup_succeeded,
         "solve": self._solve_succeeded}[rec.stage](st, rec)

    def _design_succeeded(self, st, rec):
        """A valid design: on to the face setup, unless the rerun made the same script again."""
        if rec.script_sha in st.failed_shas and self.rules.stop_repeats:
            self._log(st, rec, Action("stop", why="repeated_design: the rerun made the same script again"))
            return self._finish(st, st.last_failure)
        st.design, st.setup, st.failed_choices, st.failed_resolve = rec, None, [], None
        st.remeshing = False
        self._log(st, rec, Action("next", "setup", why="design succeeded"))
        self._queue(st, "setup", priority=LaunchPriority.HIGH)

    def _failure_limit_hit(self, st, rec):
        """Count a failure event (a failed stage, or a solve that misses a limit) on this design alone, for its whole
        life. True once it has had rounds.design_failure_limit of them."""
        metrics = (rec.result or {}).get("metrics") if rec.stage == "solve" and rec.status == "success" else None
        report = scoring.check(metrics, C.limits_from_job(st.job), rec.fidelity) if metrics else {"limits": []}
        st.failure_events += rec.status == "failed" or not all(c["ok"] for c in report["limits"])
        return st.failure_events >= self.table["rounds"]["design_failure_limit"]

    def _stop_design(self, st, rec):
        """No further launch for this design: it ends with its best solve (the one just made counts)."""
        if rec.stage == "solve" and rec.status == "success":
            self._note_solve(st, rec)
        elif rec.status == "failed":
            st.last_failure = ResultRecord.model_validate(rec.result)
        why = f"{st.failure_events} failure events: the design is stopped"
        self._log(st, rec, Action("stop", why=why), decider="code")
        self._both(f"{st.job.design_id}: {why}")
        self._settle(st, rec)

    def _setup_succeeded(self, st, rec):
        """The code check accepted the face choice: on to the solve, unless it already failed on this design."""
        if rec.choice in st.failed_choices and self.rules.stop_repeats:
            self._log(st, rec, Action("stop", why="repeated_choice: the rerun chose faces that already failed "
                                                  "to solve on this design"))
            return self._finish(st, st.last_failure)
        st.setup = rec
        self._log(st, rec, Action("next", "solve", why="setup succeeded"))
        over = {"fidelity": rec.settings.fidelity, "max_nodes": rec.settings.max_nodes}    # the mesh it will solve
        if st.remeshing:                        # the solve takes the settings the re-solve was asked with
            st.remeshing = False
            over.update(solver_threads=rec.settings.solver_threads, timeout_s=rec.settings.timeout_s)
        self._queue(st, "solve", priority=LaunchPriority.HIGH, overrides=over)

    def _solve_succeeded(self, st, rec):
        if self.rules.after_solve != "keep":
            st.failed_resolve = None
            return self._solved(st, rec)
        st.refining = False
        self._note_solve(st, rec)
        if self.rules.refine_near_limit == "code" and self._near(st):
            return self._solve_finer(st, rec)
        self._log(st, rec, Action("done", why="simulation ran"))
        self._settle(st, rec)
        if self.round is not None:      # a session's round stops once it has what earlier rounds did not supply
            self._check_goal()

    def _failure(self, st, rec):
        st.last_failure = ResultRecord.model_validate(rec.result)
        if self.rules.after_failure == "llm":
            return self._llm_failure(st, rec)
        if self._in_refine(st, rec):
            return self._refine_failed(st, rec)
        action = self.decide_action(st, rec)
        self._log(st, rec, action)
        if self.rules.after_failure == "rules":
            st.closer = ("rules", action.why)
        if rec.reason == "simulation" and rec.choice is not None:
            st.failed_choices.append(rec.choice)
        if action.kind != "rerun":
            return self._finish(st, st.last_failure)
        self._rerun(st, rec, action.stage, action.hint)
        return None

    def _llm_failure(self, st, rec):
        """A failed stage when the model decides failures: a failed refine keeps the best solve, a routine failure
        (routine_failures_to_rules) goes to the rules, anything else to the model."""
        if self._in_refine(st, rec):
            return self._refine_failed(st, rec)
        st.remeshing = False
        if rec.reason == "simulation" and rec.choice is not None:
            st.failed_choices.append(rec.choice)
        if self._routine(st, rec):
            action = self.decide_action(st, rec)
            if action.kind == "rerun":
                st.rule_fixed.add(rec.stage)
            self._log(st, rec, action, decider="rules")
            return self._apply_rules_action(st, rec, action)
        return self._ask(st, rec)

    def _in_refine(self, st, rec):
        """Is this stage part of a refine: the meshing, or the solve after it."""
        return st.refining and rec.stage in ("setup", "solve")

    def _refine_failed(self, st, rec):
        """A re-solve failed: the best earlier solve stands. Remember what failed, for the model."""
        if "mesh too fine" in (rec.error or "") and rec.settings.max_nodes:
            st.node_floor = rec.settings.max_nodes
        error = rec.error or rec.reason or ""
        # of "mesh too fine" keep the node counts only: the rest of that text blames short edges
        error = error.split(". ")[0] if "mesh too fine" in error else error[-300:]
        st.failed_resolve = {"times": (st.failed_resolve or {}).get("times", 0) + 1, "fidelity": rec.fidelity,
                             "max_nodes": rec.settings.max_nodes, "error": error}
        if self.rules.setup_prepares:
            st.failed_resolve["mesh"] = {k: getattr(rec.settings, k) for k in MESH_NUMBERS}
        st.refining = st.remeshing = False
        self._finer_solve_failed(st, rec.fidelity)
        self._log(st, rec, Action("done", why="refine failed: the best earlier solve stands"))
        self._settle(st, rec)
        if self.rules.cloud_controller or self.round is not None:
            self._check_goal()                   # the earlier result counts now

    def _retry_hint(self, st, stage, hint):
        """The hint of a retried CAD launch, with what the design's first launch was told (a fix of another design,
        an earlier round's script), so the retry does not forget why the design was made. A retry that shows no
        script of its own (a cut-off reply) gets the first hint as it was, script included."""
        first = st.launch_hint
        if stage != "design" or not first:
            return hint
        if "```" in (hint or ""):                   # one script only: the one to work from
            text = re.sub(r"```.*?```\n?", "", first, flags=re.S).strip()
            first = files.fill(files.prompt("builder", "rerun_earlier_instructions"), instructions=text)
        return "\n\n".join(x for x in (first, hint) if x)

    def _rerun(self, st, rec, stage, hint, overrides=None, priority=LaunchPriority.NORMAL, rules_step=False):
        """Retry `stage` of a failed design: clear what the stage replaces and queue the launch."""
        st.reruns += 1
        if stage == "design":
            sha = rec.script_sha if rec.stage == "design" else (st.design.script_sha if st.design else None)
            if sha:
                st.failed_shas.add(sha)
            st.design = st.setup = None
        elif stage == "setup":
            st.setup = None
        if rules_step and self.rules.rerun_temperature_step == "rule_reruns":
            overrides = {**self._rules_step(st, stage), **(overrides or {})}
        reuse = None
        if (stage == "solve" and st.setup is not None
                and any((overrides or {}).get(k) is not None for k in MESH_SETTINGS)):
            stage, reuse, st.remeshing = "setup", st.setup, True        # another mesh is made in setup
        self._queue(st, stage, hint=self._retry_hint(st, stage, hint), priority=priority, overrides=overrides,
                    reuse=reuse)

    def decide_action(self, st, rec) -> Action:
        """After a failed stage when the model does not decide it: after_failure stop or rules, or a routine
        failure (routine_failures_to_rules)."""
        if self.rules.after_failure == "stop":
            return Action("stop", why=f"{self.mode} mode: no reruns")
        return rules_action(st, rec, self.table["rules"])

    def _apply_rules_action(self, st, rec, action):
        if action.kind != "rerun":
            return self._settle(st, rec)
        return self._rerun(st, rec, action.stage, action.hint, rules_step=True)

    def _finish(self, st, base, disposition=None):
        st.result = finalize_result(base, st.records)
        st.terminal = True
        st.disposition = disposition or {"success": "kept"}.get(base.status, base.status)
        self._mark_unconfirmed(st)
        d = self.workdir / st.job.design_id
        d.mkdir(parents=True, exist_ok=True)
        who, why = self._who_ended(st)
        (d / "ended.json").write_text(json.dumps({"by": who, "why": why}))     # before result.json: the view reads both
        (d / "result.json").write_text(st.result.model_dump_json(indent=2))
        best = st.best_solve
        runlog.write("design_settled", round=self.round_no, design_id=st.job.design_id, disposition=st.disposition,
                     ended_by=who, status=base.status, stage=base.stage, reason=base.reason, error=base.error,
                     best_solve=None if best is None else {"launch_no": best.launch_no, "fidelity": best.fidelity})

    def _who_ended(self, st):
        """(who, why) a design is over: the LLM, the rules, code, you or AuCaM."""
        if st.discarded:
            return "LLM", "it discarded the design"
        if self.ended:
            return ENDED_BY.get(self.end_reason, ("code", self.end_reason))
        return st.closer or ("code", "")

    def _cancelled_result(self, st, why):
        stage = "design" if st.design is None else ("setup" if st.setup is None else "simulate")
        return ResultRecord(
            design_id=st.job.design_id, round=st.job.round, status="cancelled", stage=stage,
            reason=f"campaign_{why}", resume_at=PREVIOUS[stage],
            error=f"the campaign ended ({why}) before {stage}")

    def close_unfinished(self, why):
        """Designs still open when the campaign ended (spending limit, idle, stop): a cancelled record each,
        naming the stage that did not run. A design that has a solve returns its best solve instead, and one that
        was waiting for a decision returns its last failure."""
        for st in self.designs.values():
            if st.terminal:
                continue
            if not self.ended:                   # AuCaM ended its campaign under the round
                st.closer = ("AuCaM", f"its campaign ended ({why})")
            if st.best_solve is not None or (st.awaiting is not None and st.last_failure is not None):
                self._settle(st, why=why)
            else:
                self._finish(st, self._cancelled_result(st, why))

    # ---- logging ----
    def _stats(self, st, rec):
        return {"reruns": st.reruns, "launches": dict(st.launches), "local_tokens": st.local_tokens,
                "seconds": rec.seconds, "fidelity": rec.fidelity, "signals": rec.signals,
                "warnings": rec.warnings[:5], "spend": rec.spend.model_dump(),
                "error": (rec.error or "")[:300] or None}

    def _append(self, filename, text):
        with open(self.workdir / filename, "a") as f:
            f.write(text)

    def _stamp(self):
        return f"[{time.time() - self.t0:6.1f}s] "

    def _record_decision(self, row):
        """Keep a decision row in memory and in decisions.jsonl."""
        self.decisions.append(row)
        self._append("decisions.jsonl", json.dumps(row, default=str) + "\n")

    def _write_row(self, row):
        """A decision row: the data file, the detailed log and the short log."""
        self._record_decision(row)
        self._say(narrate(row))
        self._event(simple_lines(row))

    def _event(self, lines):
        """The short status lines (started, moved, stopped, finished, each with its reason): <workdir>/events.txt,
        and the screen when echo is on."""
        if isinstance(lines, str):
            lines = [lines]
        if not lines:
            return
        stamp = self._stamp()
        text = "".join(stamp + ln + "\n" for ln in lines)
        self._append("events.txt", text)
        if self.echo:
            print(text, end="", flush=True)

    def _both(self, text):
        """A line for both logs: the short one and the detailed one."""
        self._say(text)
        self._event(text)

    def _say(self, lines):
        """Detailed plain-language log of the decisions, with the model's reasons and advice: <workdir>/decisions.txt."""
        if isinstance(lines, str):
            lines = [lines]
        stamp = self._stamp()
        text = ""
        for ln in lines:
            if ln.startswith("    "):                    # a detail line: indented under the sentence above
                text += " " * len(stamp) + ln.strip() + "\n"
            else:
                text += stamp + ln + "\n"
        self._append("decisions.txt", text)

    def _log(self, st, rec, action, **extra):
        row = {"ts": round(time.time(), 3), "mode": self.mode, "design_id": st.job.design_id,
               "after": {"stage": rec.stage, "status": rec.status, "reason": rec.reason, "launch_no": rec.launch_no},
               "snapshot": self._stats(st, rec),
               "action": {"kind": action.kind, "stage": action.stage, "hint": action.hint is not None,
                          "why": action.why}, **extra}
        st.closer = (DECIDERS.get(extra.get("decider"), "code"), action.why)
        self._write_row(row)

    def get_summary(self):
        return {"mode": self.mode, "decisions": len(self.decisions), "unmatched_completions": self.lost,
                "controller_calls": self.n_calls, "fallbacks": self.fallbacks, "end_reason": self.end_reason,
                "designs": {did: {"status": st.result.status if st.result else None,
                                  "reason": st.result.reason if st.result else None,
                                  "disposition": st.disposition,
                                  "launches": dict(st.launches), "reruns": st.reruns}
                            for did, st in self.designs.items()}}

    # ---- the cloud controller: reading the state ----
    def _budget(self):
        """The budget as the controller model sees it: the money and compute, and the decisions it has left."""
        return {**self.costs.snapshot(), "decisions_left": max(0, self.cfg["max_decisions"] - self.n_calls)}

    def _resources(self):
        """The machine as the model sees it: what is running and the limits."""
        in_flight = {s: sum(1 for d in self.designs.values() if d.inflight == s) for s in STAGES}
        if self.rules.free_prompt:               # the free prompt speaks of local_model_limit, not gpu_slots
            return {"in_flight": in_flight, "local_model_limit": local_model_limit(self.table),
                    "cpu_cores": cpu_threads(self.table)}
        return {"in_flight": in_flight, "parallel": self.table["parallel"], "claims": self.table["claims"],
                "gpu_slots": self.table["capacity"].get("gpus"), "cpu_cores": cpu_threads(self.table)}

    def _state(self, st):
        if st.terminal:
            return st.disposition or "done"
        if st.awaiting is not None:
            return "deciding"
        if st.inflight:
            return f"running:{st.inflight}"
        return "idle"

    def _rows(self):
        rows = []
        for did, st in self.designs.items():
            b = st.best_solve
            rows.append({"design_id": did, "state": self._state(st), "status": "success" if b is not None else "none",
                         "fidelity": b.fidelity if b is not None else None,
                         "metrics": ((b.result or {}).get("metrics") or {}) if b is not None else {},
                         "discarded": st.discarded, "warnings": len(b.warnings) if b is not None else 0,
                         "parent": st.parent, "failed_resolve": st.failed_resolve,
                         "near_limit": list(self._near(st))})
            if self.rules.setup_prepares:       # node counts say how fine a result is, in place of fidelity
                rows[-1]["nodes"] = b.mesh.get("n_nodes") if b is not None else None
                rows[-1]["nodes_to_confirm"] = (round(CONFIRM_NODE_RATIO * rows[-1]["nodes"])
                                                if rows[-1]["nodes"] else None)
                rows[-1]["no_more_re_solves"] = b is not None and not self._may_solve_finer(st)
        return rows

    def _view(self, st, kind):
        designs = {}
        for did, d in self.designs.items():
            designs[did] = {"state": self._state(d), "solved": d.best_solve is not None, "discarded": d.discarded,
                            "terminal": d.terminal, "deciding": d.awaiting is not None, "inflight": d.inflight,
                            "has_design": d.design is not None, "has_choice": d.setup is not None,
                            "reruns": d.reruns, "refines": d.refines, "local_tokens": d.local_tokens,
                            "fixes": sum(1 for o in self.designs.values() if o.parent == did),
                            "worth_refining": bool(self._near(d)) and self._may_solve_finer(d)}
        return {"kind": kind, "prepared": self.rules.setup_prepares,
                "trigger": st.job.design_id if st is not None else None, "ended": self.ended,
                "gpu_free": self._gpu_free(), "caps_apply": self.rules.caps, "end_round": self._may_end_round(),
                "rerun_from_solve": self.rules.rerun_from_solve,
                "n_designs": len(self.designs) + len(self._planning()), "budget_left": self.costs.has_room(),
                "bounds": self.bounds,
                "caps": {"rerun_cap": self.table["rules"]["rerun_cap"], "refine_cap": self.cfg["refine_cap"],
                         "fix_cap": self.cfg["fix_cap"], "max_designs": self.cfg["max_designs"]},
                "designs": designs}

    def _focus(self, st, rec):
        out = {"design_id": st.job.design_id, "stage": rec.stage, "status": rec.status, "reason": rec.reason,
               "launch_no": rec.launch_no, "seconds": rec.seconds, "fidelity": rec.fidelity,
               "error": (rec.error or "")[-600:] or None, "warnings": rec.warnings[:5], "signals": rec.signals,
               "mesh": rec.mesh or None, "interface_faces": rec.interface_faces or None}
        g = rec.geometry or (st.design.geometry if st.design is not None else {}) or {}
        out["geometry"] = {k: g[k] for k in ("bbox_mm", "volume_mm3", "n_faces", "n_cylinders") if k in g}
        if rec.stage == "solve" and rec.status == "success":
            metrics = (rec.result or {}).get("metrics") or {}
            out["metrics"] = {k: v for k, v in metrics.items() if v is not None}
            out["limits_report"] = scoring.check(metrics, self.limits, rec.fidelity)
        out["this_design"] = {
            "reruns": st.reruns, "rerun_cap": self.table["rules"]["rerun_cap"], "refines": st.refines,
            "refine_cap": self.cfg["refine_cap"], "launches": dict(st.launches), "local_tokens": st.local_tokens,
            "failed_choices": st.failed_choices[-3:], "failed_scripts": len(st.failed_shas), "parent": st.parent,
            "refine_needs_max_nodes_above": st.node_floor,
            "history": [{"stage": r.stage, "launch_no": r.launch_no, "status": r.status, "reason": r.reason,
                         "fidelity": r.fidelity, "seconds": round(sum(r.seconds.values()), 1)}
                        for r in st.records[-6:]]}
        return out

    def _snapshot(self, st, rec, kind, idle=None, new=None):
        if st is not None:
            focus = self._focus(st, rec)
        elif kind == "user":
            focus = {"new_operator_messages": new}
        elif kind == "round":
            focus = {"round_check": "end this round now, or go on?",
                     "failed_or_missed_designs": self._failed_designs()}
        else:
            focus = {"idle": idle}
        return C.build_snapshot(
            kind=kind, focus=focus, rows=self._rows(), limits=self.limits, priorities=self.priorities,
            goal_k=self.goal["feasible_designs"], budget=self._budget(),
            resources=self._resources(), legal=C.legal_actions(self._view(st, kind)), bounds=self.bounds,
            brief=self.brief, user=self.user_notes[-10:], round_info=self._round_state())

    # ---- decision points ----
    def _routine(self, st, rec):
        """Does a rule handle this failure before the model? (routine_failures_to_rules in settings/modes.csv)
        Once per process of a design: the rules fix its CAD creation once, its face selection once, and so on; the
        next failure of that process goes to the model. A design with no retry left goes to the model too, which can
        still start another design."""
        for pat in self.rules.routine_failures_to_rules:
            stage, _, reason = pat.partition(":")
            if stage not in ("*", rec.stage) or reason not in ("*", rec.reason):
                continue
            return stage == "*" or (rec.stage not in st.rule_fixed
                                    and st.reruns < self.table["rules"]["rerun_cap"])
        return False

    @staticmethod
    def _same_model(a, b):
        """Two solves of one design and one face choice: only their meshes differ."""
        return a.step_path == b.step_path and a.choice == b.choice

    def _verdict(self, rec):
        metrics = (rec.result or {}).get("metrics") or {}
        return tuple(c["ok"] for c in scoring.check(metrics, self.limits)["limits"])

    def _model_solves(self, st):
        """The successful solves of the best solve's design and faces, the coarsest mesh first."""
        b = st.best_solve
        found = [r for r in st.records if r.stage == "solve" and r.status == "success" and self._same_model(r, b)]
        return sorted(found, key=lambda r: r.mesh.get("n_nodes", 0))

    def _confirmed(self, st):
        """setup_prepares: the finest mesh and one with far fewer nodes (confirm_node_ratio) agree on every limit."""
        solves = self._model_solves(st)
        if len(solves) < 2:
            return False
        fine = solves[-1]
        coarser = [r for r in solves[:-1]
                   if fine.mesh.get("n_nodes", 0) >= CONFIRM_NODE_RATIO * r.mesh.get("n_nodes", 0)]
        return bool(coarser) and self._verdict(coarser[-1]) == self._verdict(fine)

    def _may_solve_finer(self, st):
        """setup_prepares: not after unconfirmed_refine_cap re-solves of this design and faces."""
        return not self.rules.setup_prepares or len(self._model_solves(st)) <= UNCONFIRMED_REFINE_CAP

    def _note_solve(self, st, rec):
        b = st.best_solve
        if self.rules.setup_prepares:       # the finer mesh of one model wins; another model replaces the last
            nodes = rec.mesh.get("n_nodes", 0)
            if b is None or not self._same_model(rec, b) or nodes >= b.mesh.get("n_nodes", 0):
                if b is not None and (not self._same_model(rec, b) or nodes > b.mesh.get("n_nodes", 0)):
                    st.finer_failed = False
                st.best_solve = rec
            return
        if b is None or C.FIDELITY_RANK.get(rec.fidelity, 0) >= C.FIDELITY_RANK.get(b.fidelity, 0):
            if b is not None and C.FIDELITY_RANK.get(rec.fidelity, 0) > C.FIDELITY_RANK.get(b.fidelity, 0):
                st.finer_failed = False
            st.best_solve = rec

    # ---- a result near a limit (refine_near_limit in settings/modes.csv) ----
    def _margin(self, st):
        """The margin the design's best solve must clear to be trusted, or None: the rule is off, there is no
        solve, it is already the finest, or a finer solve failed."""
        b = st.best_solve
        if self.rules.refine_near_limit == "off" or b is None or st.finer_failed:
            return None
        if self._confirmed(st) if self.rules.setup_prepares else C.next_fidelity(b.fidelity) is None:
            return None
        return self.table["rules"].get("refine_margin", C.REFINE_MARGIN)

    def _near(self, st):
        """The limits the best solve is too close to for a verdict; empty: none."""
        margin = self._margin(st)
        if margin is None or st.discarded:
            return ()
        return C.near_limits((st.best_solve.result or {}).get("metrics") or {}, C.limits_from_job(st.job), margin)

    def _solve_finer(self, st, rec):
        """refine_near_limit code: the same design and faces, one level finer. Not counted against refine_cap."""
        finer = C.next_fidelity(st.best_solve.fidelity)
        why = f"close to the {' and '.join(self._near(st))} limit: solving again at {finer}"
        self._log(st, rec, Action("next", "setup", why=why), decider="code")
        st.refining, st.remeshing, st.refine_fidelity = True, True, finer
        self._queue(st, "setup", priority=LaunchPriority.HIGH, overrides={"fidelity": finer}, reuse=st.best_solve)

    def _finer_solve_failed(self, st, fidelity):
        """A solve above the best one's level did not finish: stop waiting for it."""
        b = st.best_solve
        if b is not None and (self.rules.setup_prepares
                              or C.FIDELITY_RANK.get(fidelity, 0) > C.FIDELITY_RANK.get(b.fidelity, 0)):
            st.finer_failed = True

    def _mark_unconfirmed(self, st):
        """On a finished design's result: the margin it still has to clear (a session counts by it too), and a
        warning when it is close to a limit without a finer solve."""
        if st.result.status != "success":
            return
        st.result.confirm_margin = self._margin(st)
        near = self._near(st)
        if near:
            st.result.warnings = [*st.result.warnings, f"close to the {' and '.join(near)} limit and not "
                                  "confirmed by a finer solve: it does not count toward the goal"]
        elif st.finer_failed:
            st.result.warnings = [*st.result.warnings, "a finer solve failed: the earlier result stands, "
                                  "unconfirmed"]

    def _solved(self, st, rec):
        """A solve succeeded and after_solve is not keep: the goal check, then keep it or ask the model."""
        st.refining = False
        self._note_solve(st, rec)
        if self._check_goal():
            self._log(st, rec, Action("done", why="requirements met: the campaign ends"), decider="code")
            return None
        if self.rules.refine_near_limit == "code" and self._near(st):
            return self._solve_finer(st, rec)
        return self._ask(st, rec)

    def _ask(self, st, rec):
        kind = "failure" if rec.status == "failed" else "solve"
        st.awaiting = {"placeholder": True, "dropped": False}      # so that the snapshot shows it as deciding
        call, why = self._start_call("stage", st, self._snapshot(st, rec, kind), self._reply_form(), rec=rec)
        if call is None:
            return self._fallback(st, rec, why)
        if kind == "failure":
            w = rules_action(st, rec, self.table["rules"])
            call["rules_would"] = {"kind": w.kind, "stage": w.stage, "why": w.why}
        else:
            call["rules_would"] = {"kind": "done", "stage": None, "why": "simulation ran"}
        st.awaiting = call
        return None

    def _fallback(self, st, rec, why, call=None, reply=None, err=None, applied=(), rejected=()):
        """The model could not decide: no_answer_on_failure rules takes the rules' action for a failure, stop
        leaves the run unchanged (a failed design ends with its failure); a solve is kept either way."""
        self.fallbacks += 1
        st.awaiting = None
        decider = ("fallback: " + str(why))[:160]
        if rec.status == "failed" and self.rules.no_answer_on_failure == "rules":
            action = rules_action(st, rec, self.table["rules"])
            self._log_llm(st, rec, call, reply, err, decider + " -> rules", list(applied), list(rejected), action=action)
            st.closer = ("rules", action.why)
            return self._apply_rules_action(st, rec, action)
        action = Action("stop" if rec.status == "failed" else "done", why="left unchanged: " + str(why))
        self._log_llm(st, rec, call, reply, err, decider, list(applied), list(rejected), action=action)
        st.closer = ("code", "the LLM gave no usable answer")
        return self._settle(st, rec)

    def _reply_form(self):
        """The response schema of an action reply. setup_prepares: none. With the mesh numbers the form is past what
        the API accepts (400 Schema is too complex), so the prompt states the format and validate_actions checks
        each action."""
        return None if self.rules.setup_prepares else C.ReplyIn

    @staticmethod
    def _parse(reply, err):
        """(actions, None) from a model reply, or (None, why) when there is no usable answer."""
        return (None, err) if reply is None else C.parse_reply(reply.text)

    def _validate_and_apply(self, call, raw, st, rec, kind):
        """Check the model's actions and apply the valid ones. Returns (applied, rejected)."""
        valid, rejected = C.validate_actions(raw, {**self._view(st, kind), "fix_candidates": _fix_order(call)})
        applied = []
        for action in valid:
            problem = self._apply(st, rec, action)
            if problem is None:
                applied.append(action)
            else:
                rejected.append({"index": None, "action": action, "reasons": [problem]})
        return applied, rejected

    def _resolve_stage(self, call, reply, err):
        st, rec = call["st"], call["rec"]
        if st.awaiting is not call or self.ended:
            return
        st.awaiting = None
        raw, perr = self._parse(reply, err)
        if raw is None:
            return self._fallback(st, rec, perr or "no reply", call, reply, err)
        call["raw"] = raw
        kind = "failure" if rec.status == "failed" else "solve"
        applied, rejected = self._validate_and_apply(call, raw, st, rec, kind)
        if st.terminal or st.inflight:                              # this design has its answer
            return self._log_llm(st, rec, call, reply, err, "llm", applied, rejected)
        did = st.job.design_id
        if any(isinstance(r["action"], dict) and r["action"].get("design_id") == did for r in rejected):
            return self._fallback(st, rec, "an action on this design was not valid", call, reply, err, applied, rejected)
        # a valid reply with no action for this design: a solve stands, a failure ends the design
        if kind == "solve":
            why = "the LLM's reply had no action for this design: the solve stands"
        else:
            why = "the LLM's reply had no retry for this design: it ends with its failure"
            cap = self.table["rules"]["rerun_cap"]
            if self.rules.caps and st.reruns >= cap:
                why += f" (all {cap} of its retries were used)"
        self._log_llm(st, rec, call, reply, err, "llm", applied, rejected,
                      action=Action("done" if kind == "solve" else "stop", why=why))
        st.closer = ("code", why)
        return self._settle(st, rec)

    def _resolve_start(self, call, reply, err):
        self.start_call = None
        if reply is None:
            parsed, note, bad = {}, err, True
        else:
            try:
                parsed, note = C.parse_start(reply.text, self.bounds, self.rules.setup_prepares)
            except Exception as e:                 # a reply that cannot be checked takes the table values, never a re-ask
                parsed, note = {}, f"{type(e).__name__}: {e}"[:300]
            call["raw"] = parsed
            bad = not parsed and note is not None
        if bad:
            self.fallbacks += 1
        if self.rules.model_sets_solver_threads != "always":
            for s in parsed.values():
                s.pop("solver_threads", None)      # the value table's number stands (settings/modes.md)
        if self.rules.setup_prepares:           # no fidelity levels, and a solve has no mesh to set
            for stage, s in parsed.items():
                for k in ("fidelity",) + (MESH_NUMBERS if stage == "solve" else ()):
                    s.pop(k, None)
        self.defaults = parsed
        self.ready = True
        self._log_llm(None, None, call, reply, err, f"fallback: {note}" if bad else "llm",
                      [{"defaults": parsed}] if parsed else [], [{"note": note}] if note else [],
                      action=Action("defaults", why="first-launch settings"))

    def _resolve_idle(self, call, reply, err):
        self.idle_call = None
        if self.ended:
            return
        applied, rejected = [], []
        raw, perr = self._parse(reply, err)
        if raw is None:
            self.fallbacks += 1
            decider = f"fallback: {perr}"
        else:
            decider = "llm"
            call["raw"] = raw
            applied, rejected = self._validate_and_apply(call, raw, None, None, "idle")
        self._log_llm(None, None, call, reply, err, decider, applied, rejected)
        if not applied and self._quiet():
            self._end("no_further_work")

    def _resolve_user(self, call, reply, err):
        """The model's answer to an operator message: its short reply goes to the terminal, its actions are applied."""
        self.user_call = None
        if self.ended:
            return
        applied, rejected = [], []
        raw, perr = self._parse(reply, err)
        if raw is None:
            self.fallbacks += 1
            decider = f"fallback: {perr}"
            self._event(f"LLM: could not act on your message ({perr})")
        else:
            decider = "llm"
            call["raw"] = raw
            applied, rejected = self._validate_and_apply(call, raw, None, None, "user")
            msg = C.reply_message(reply.text)
            if msg:
                self._event(f"LLM -> you: {msg}")
        self._log_llm(None, None, call, reply, err, decider, applied, rejected)

    def _user_check(self):
        """Lines the operator typed in the terminal. "stop" or "q" ends the campaign. In a mode with
        operator_messages every other line goes to the model at once, as a decision point of its own (messages that
        arrive while the model is answering wait and go together; never refused for cost)."""
        while True:
            try:
                text = str(self.user_feed.get_nowait()).strip()
            except queue.Empty:
                break
            if not text:
                continue
            command = text.lower() in STOP_WORDS
            note = {"at_s": round(time.time() - self.t0), "text": text[:500]}
            if command and not self.ended:
                self._event(f"you: {text}")
                self._end("stopped_by_user")
                continue
            self.user_notes.append(note)         # a session reads these, a stop typed during the grace period too
            if self.ended:
                self._event(f"you: {text}  (the campaign is already ending; not sent to the model)")
                continue
            self._event(f"you: {text}")
            drop = DISCARD_LINE.fullmatch(text)
            if drop:                         # a command in every mode: carrying it out needs no model
                self._discard_by_command(drop.group(1))
                continue
            if self.rules.operator_messages:
                self.user_pending.append(text[:500])
        if not self.rules.cloud_controller:
            return
        if self.user_pending and self.user_call is None and self.started and not self.ended:
            new, self.user_pending = self.user_pending, []
            call, why = self._start_call("user", None, self._snapshot(None, None, "user", new=new), self._reply_form(),
                                         force=True)
            if call is None:
                self._event(f"LLM: could not take your message ({why})")
            else:
                self.user_call = call

    def _discard_by_command(self, design_id):
        """The operator's "discard design <id>": its running stage gets AuCaM's CANCEL at once (_discard)."""
        st = self.designs.get(design_id)
        if st is None:
            self._event(f"no design {design_id} in this round: nothing discarded")
        elif not self.started:
            self._event(f"the designs have not started yet: {design_id} not discarded")
        elif st.discarded:
            self._event(f"{design_id} is already discarded")
        else:
            self._discard(st, "discarded by the operator")
            self._event(f"discarded {design_id}" + (": its running stage is being cancelled" if st.inflight else ""))

    def _gpu_slots(self):
        """How many design or setup launches may run at once: the GPU slots in the value table."""
        return max(1, int(self.table["capacity"].get("gpus", 1)))

    def _gpu_free(self):
        """Is a GPU slot free: fewer design and setup launches running or queued than slots."""
        busy = sum(1 for d in self.designs.values() if d.inflight in ("design", "setup"))
        return busy + len(self._planning()) < self._gpu_slots()

    # ---- idle trigger and the start call ----
    def _begin(self):
        """first_launch_settings llm: one call for the first-launch settings before anything launches."""
        if self.ready or self.start_call is not None or self.ended:
            return
        names = (C.SettingsInPrepared if self.rules.setup_prepares else C.SettingsIn).model_fields
        snap = C.build_start_snapshot(
            brief=self.brief, limits=self.limits, budget=self._budget(), resources=self._resources(),
            defaults={k: v for k, v in self.settings.model_dump().items()
                      if k in names and not (self.rules.setup_prepares and k == "fidelity")},
            bounds=self.bounds, n_designs=len(self.designs), goal_k=self.goal["feasible_designs"],
            round_info=self._round_state() if self.round is not None and self.round.feedback else None)
        call, why = self._start_call("start", None, snap,
                                     C.prepared_schema(C.StartInPrepared) if self.rules.setup_prepares else C.StartIn)
        if call is None:
            self.fallbacks += 1
            self.ready = True
            self._log_llm(None, None, None, None, why, f"fallback: {why}", [], [],
                          action=Action("defaults", why="table values"))
        else:
            self.start_call = call

    def _quiet(self):
        """Nothing running, queued, being decided or being planned."""
        return (not self.pending and not self._planning() and self.round_call is None
                and all(d.inflight is None and d.awaiting is None for d in self.designs.values()))

    def _idle_groups(self):
        """["gpu"] when a local-model slot is free: fewer design and setup launches running, queued or being
        planned than slots. An idle CPU triggers nothing. Empty while any decision is open, since that decision
        may launch work."""
        n_gpu = len(self._planning())
        for st in self.designs.values():
            if st.awaiting is not None:
                return []
            n_gpu += st.inflight in ("design", "setup")
        if n_gpu < self._gpu_slots() and len(self.designs) + len(self._planning()) < self.cfg["max_designs"]:
            return ["gpu"]
        return []

    def _idle_check(self):
        """Fire a decision when a local-model slot is free, without waiting for the other launches."""
        if self.ended or not self.started or self.idle_call is not None:
            return
        quiet = self._quiet()
        if not self.costs.has_room():
            if quiet:
                self._end("compute_exhausted")
            return
        groups = self._idle_groups()
        if not groups:
            if quiet:
                self._end("no_further_work")
            return
        now = time.time()
        if not quiet and now - self.last_idle < self.cfg["idle_cooldown_s"]:
            return
        self.last_idle = now
        call, why = self._start_call("idle", None, self._snapshot(None, None, "idle", idle=groups), self._reply_form())
        if call is None:
            self.fallbacks += 1
            self._log_llm(None, None, None, None, why, f"fallback: {why}", [], [])
            if quiet:
                self._end("no_further_work")
            return
        self.idle_call = call

    # ---- applying actions ----
    def _apply(self, st, rec, a):
        """Do one validated action. Returns None, or the reason it could not be done. st and rec are the design
        and the stage record being decided (None for an idle decision)."""
        if a.get("settings") and not self._model_may_set_threads():
            a["settings"].pop("solver_threads", None)
        if a.get("settings") and self.rules.setup_prepares:
            a["settings"].pop("fidelity", None)
        kind, over = a["action"], (a.get("settings") or None)
        prio = _priority(a.get("priority"))
        if self.ended and kind not in ("keep", "cancel"):
            return "the campaign has ended"
        if kind == "stop":
            self._end("stopped_by_user")
        elif kind == "end_round":
            self._end("llm_end_round")
        elif kind == "keep":
            st.closer = ("LLM", a.get("why") or "kept")
            self._settle(st, rec)
        elif kind == "cancel":
            self._discard(self.designs[a["design_id"]], a.get("why") or "cancelled by the controller")
        elif kind == "rerun":
            return self._apply_rerun(st, rec, a, prio, over)
        elif kind == "refine":
            return self._apply_refine(a, prio, over)
        else:
            return self._variant(a, prio, over)
        return None

    def _model_may_set_threads(self):
        """model_sets_solver_threads in settings/modes.csv: never, after_operator_message (you typed one) or always."""
        allowed = self.rules.model_sets_solver_threads
        return allowed == "always" or (allowed == "after_operator_message" and bool(self.user_notes))

    def _repeats_launch(self, st, stage, over, hint):
        """True when an identical launch was already made. Without stop_repeats the model may repeat itself."""
        if not self.rules.stop_repeats:
            return False
        settings = self._settings_for(st, stage, over).model_dump()
        return C.launch_signature(st.job.design_id, stage, settings, hint) in self.signatures

    def _apply_rerun(self, st, rec, a, prio, over):
        """Retry a failed design from `from_stage`, with the code-built hint plus the model's note."""
        stage = a["from_stage"]
        hint = C.compose_hint(self._rerun_hint(st, rec, stage), a.get("advice"))
        if self._repeats_launch(st, stage, over, self._retry_hint(st, stage, hint)):
            return "an identical launch was already made"
        self._rerun(st, rec, stage, hint, over, prio)
        return None

    def _apply_refine(self, a, prio, over):
        """Solve a design again with other settings (no model call)."""
        t = self.designs[a["design_id"]]
        hint = C.compose_hint(None, a.get("advice"))
        if self.rules.stop_repeats:
            nodes = self._settings_for(t, "setup", over).max_nodes
            if t.node_floor and nodes is not None and nodes <= t.node_floor:
                return (f"a solve of this design already failed on the mesh node limit at max_nodes {t.node_floor}: "
                        "raise max_nodes above that, or do not refine it")
            if self._repeats_launch(t, "setup", over, hint):
                return "an identical solve was already made"
        if t.awaiting is not None:
            self._drop_call(t.awaiting)
            t.awaiting = None
        if t.terminal:
            t.terminal, t.result = False, None
        t.refines += 1
        t.refining = t.remeshing = True         # the same faces, meshed again in setup; the solve follows
        if self.rules.setup_prepares:
            over = self._finer_mesh(t.best_solve, over or {})
        t.refine_fidelity = None if self.rules.setup_prepares else self._settings_for(t, "setup", over).fidelity
        self._queue(t, "setup", hint=hint, priority=prio, overrides=over, reuse=t.best_solve)
        return None

    def _setup_of(self, st, rec):
        """The setup that chose the faces of this record (a solve, or another meshing of them)."""
        return next((r for r in reversed(st.records) if r.stage == "setup" and r.status == "success"
                     and self._same_model(r, rec)), rec)

    def _finer_mesh(self, best, over):
        """The settings of a re-solve's setup. Mesh numbers the model left out are those of the last mesh; when it
        gave none at all, code asks for about twice the nodes."""
        if any(over.get(k) is not None for k in MESH_NUMBERS):
            last = {k: best.mesh[k] for k in MESH_NUMBERS if best.mesh.get(k) is not None}
            return {**last, **over}
        (_, finest), (smallest, _) = MESH_RANGES["elements_across"], MESH_RANGES["size_floor_mm"]
        low, high = MESH_RANGES["node_budget"]
        budget = int(min(max(2 * best.mesh.get("n_nodes", low), low), high))
        self._event(f"{best.design_id}: the re-solve named no mesh numbers: code asks for up to {budget:,} nodes")
        return {**over, "elements_across": finest, "size_floor_mm": smallest, "node_budget": budget}

    def _rerun_hint(self, st, rec, stage):
        """The retry text: the same facts the rules use. The model's note is added by compose_hint."""
        if stage == "solve":                       # no model call: nothing to tell it
            return None
        if stage == "setup":
            return setup_hint(rec.error)
        if rec.stage == "design":
            if rec.reason == "builder_length":
                return length_hint()
            script = read_script(rec.script_path)
            if script is None:                     # no reply to show (a model error or a crash): nothing to add
                return None
            return design_hint(script, rec.error, rec.reason)
        script = read_script(st.design.script_path if st.design is not None else None)
        return retry_prompt(script, rec.error) if script is not None else None

    def _variant(self, a, prio, over):
        mode, pid = a["mode"], a.get("parent_id")
        if mode == "fresh" and self.variant_planner is not None and not pid:    # with pid: reuse its instructions
            return self._start_plan(a, prio, over)
        parent = self.designs.get(pid) if pid else None
        hint = None
        if mode == "from_parent":
            script = read_script(parent.best_solve.script_path)
            if script is None:
                return f"the script of parent {pid!r} is missing"
            metrics = (parent.best_solve.result or {}).get("metrics") or {}
            level = parent.best_solve.fidelity
            if self.rules.setup_prepares:
                level = f"{parent.best_solve.mesh.get('n_nodes', 0):,}-node"
            hint = C.variant_hint(mode, script, scoring.check(metrics, self.limits, level), a.get("advice"))
        else:
            hint = C.variant_hint(mode, None, None, a.get("advice"))
        base = (parent.job if parent is not None else self.template)
        return self._add_variant(a, base, prio, over, hint, pid if mode == "from_parent" else None)

    def _add_variant(self, a, base, prio, over, hint, parent_id, update=None):
        """Queue a new design copied from the job `base`, with a new id and seed. update: the planner's fields."""
        self.variant_n += 1                       # counts every variant, for its seed; the id has its own number
        source = None if update else base.design_id           # whose instructions the new design carries
        new_id = C.variant_id(set(self.designs), self.template.design_id, source)
        job = base.model_copy(update={**(update or {}), "design_id": new_id,
                                      "seed": (base.seed or 0) + 7919 * self.variant_n,
                                      "parent_ids": [parent_id] if parent_id else []})
        nd = DesignState(job=job, parent=parent_id, launch_hint=hint)
        self.designs[new_id] = nd
        self._queue(nd, "design", hint=hint, priority=prio, overrides=over)
        what = ("a fix of " + parent_id if parent_id else
                "another try of " + source if source and a.get("parent_id") else "new variant")
        self._event(parts(f"queued {new_id} for CAD creation ({what})",
                           ("LLM: " + a["why"]) if a.get("why") else ""))
        return None

    # ---- fresh variants written by the planner ----
    def _planning(self):
        return [c for c in self.calls if c["kind"] == "plan"]

    def _history(self):
        """What the planner reads about the designs so far."""
        out = []
        for did, st in self.designs.items():
            row = {"design": did, "intent": st.job.intent, "state": self._state(st)}
            if st.best_solve is not None:
                metrics = (st.best_solve.result or {}).get("metrics") or {}
                row["results"] = C.limit_lines(scoring.check(metrics, self.limits, st.best_solve.fidelity))
            elif st.last_failure is not None:
                row["failed"] = f"{st.last_failure.stage}: {st.last_failure.reason}"
            if st.discarded:
                row["discarded"] = True
            out.append(row)
        return out

    def _start_plan(self, a, prio, over):
        cap = self.cfg["plan_failure_cap"]
        if self.plan_failures >= cap:
            return f"the planner failed {cap} times in a row: no more fresh variants"
        self.n_plans += 1
        call = {"id": self.n_plans, "kind": "plan", "st": None, "rec": None, "t0": time.time(), "dropped": False,
                "timeout": self.cfg["plan_timeout_s"], "action": a, "priority": prio, "over": over,
                "history": self._history()}
        call["future"] = self.pool.submit(self._plan_worker, call)
        self.calls.append(call)
        self._event(parts("LLM: asked the planner for a new design", a.get("advice") or ""))
        return None

    def _plan_worker(self, call):
        """Runs on a pool thread. AuCaM charges the call like every other; it is on the round's planner row."""
        with self.switch.active(), calls.through(self.broker, abandoned=lambda: call["dropped"],
                                                 row=(self.round_no, "planner", "", 0)):
            return self.variant_planner(call["history"], call["action"].get("advice"))

    def _resolve_plan(self, call, item, err):
        if self.ended:
            return
        if item is None:
            self.plan_failures += 1
            self._both(f"no variant added: the planner gave no design ({err})")
            return
        self.plan_failures = 0
        if not self.costs.has_room():
            self._both("no variant added: the compute budget cannot afford another launch")
            return
        update = {"intent": item.intent, "prompt": item.prompt, "setup_prompt": item.setup_prompt,
                  "param_ranges": item.param_ranges}
        self._both(f"the planner's new design: {item.intent}")
        self._add_variant(call["action"], self.template, call["priority"], call["over"], None, None, update)

    def _discard(self, st, why):
        """cancel: a design that is running gets AuCaM's CANCEL (_stage_signals) and no further stage; one being
        decided or solved ends now. A solved design keeps its result on record, marked discarded: not ranked, refined or used as parent."""
        st.discarded = True
        if st.awaiting is not None:
            self._drop_call(st.awaiting)
            st.awaiting = None
        if st.inflight:
            st.cancelled = True
            self.to_cancel.add(st.job.design_id)
            return
        if st.terminal:
            st.disposition = "discarded"
            return
        self._settle(st)

    def _settle(self, st, rec=None, why=None):
        """Finish a design from what it has: its best solve, else a cancelled stage record, else its last
        failure, else a cancelled record."""
        if st.awaiting is not None:
            self._drop_call(st.awaiting)
            st.awaiting = None
        if st.best_solve is not None:
            base = ResultRecord.model_validate(st.best_solve.result)
        elif rec is not None and rec.status == "cancelled" and rec.result:
            base = ResultRecord.model_validate(rec.result)
        elif st.last_failure is not None:
            base = st.last_failure
        else:
            base = self._cancelled_result(st, why or self.end_reason or "ended")
        self._finish(st, base, "discarded" if st.discarded else None)

    # ---- the end of the campaign ----
    def _check_goal(self):
        """After every solve: do enough designs meet every limit? Then the campaign ends."""
        if self.ended:
            return True
        n = C.goal_count(self._rows(), self.limits, self.priorities)
        runlog.write("goal_check", round=self.round_no, meet_every_limit=n, needed=self.goal["feasible_designs"])
        if n >= self.goal["feasible_designs"]:
            self._end("requirements_met")
            return True
        return False

    def _end(self, why):
        """No new launches: pending launches are dropped, open decisions are dropped, designs that are not
        running are settled, and designs that are running settle in _advance when their stage finishes or, after
        rounds.stop_grace_s seconds, is stopped. Once the design goal is met there is no grace period: what is
        still running is stopped at once."""
        if self.ended:
            return
        self.ended, self.end_reason = True, why
        runlog.write("round_end", round=self.round_no, reason=why,
                     running=[d for d, st in self.designs.items() if st.inflight])
        grace_s = 0 if why == "requirements_met" else self.table["rounds"]["stop_grace_s"]
        self.switch.arm(why, grace_s)
        rest = (f" Running stages have {grace_s:g} s to finish, then they are stopped." if grace_s else
                " Running stages are stopped now.")
        word = "Round" if self.round is not None else "Campaign"      # AuCaM's campaign runs all the rounds
        said = {"llm_end_round": "the LLM ended the round.",
                "requirements_met": f"{self.goal['feasible_designs']} designs meet every limit.",
                "compute_exhausted": "the budget AuCaM tracks is used up.",
                "stopped_by_user": "you asked to stop.",
                "no_further_work": "every design is finished, the goal is not met, and the LLM has nothing more "
                                   "to try."}.get(why, f"{why}.")
        self._both(f"{word} ends: {said} Ended by {ENDED_BY.get(why, ('code', ''))[0]}."
                   + (rest if any(st.inflight for st in self.designs.values()) else ""))
        for did, stage in self.pending_ids:
            d = self.designs[did]
            d.inflight = None
            d.launches[stage] -= 1
        self.pending, self.pending_ids = [], []
        for c in self.calls:
            c["dropped"] = True
        self.calls, self.idle_call, self.start_call, self.user_call, self.round_call = [], None, None, None, None
        for st in self.designs.values():
            st.awaiting = None
            if st.terminal:
                continue
            if st.inflight:
                st.cancelled = True
            else:
                self._settle(st, why=why)
