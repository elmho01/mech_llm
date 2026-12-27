"""What every mode shares: launching the stages of each design, reading what they report, and ending the round.

A mode is a class of its own, in static_mode.py, rules_mode.py, llm_mode.py or mixed_mode.py. When a stage ends, this
class reads its StageRecord and queues the usual next launch (design, setup, solve). The mode says the rest:

    after_failure(st, rec)     a stage of design st failed
    after_solve(st, rec)       a simulation of design st succeeded
    step(obs, result)          what else the mode does on every poll of AuCaM

and it may change any setting at the top of the class. st is the DesignState, rec the StageRecord of the stage that
ended. The usual answers are at hand: _keep, _rerun, _solve_finer, _settle.

A round ends (_end) when enough designs meet every limit, the budget is used up, nothing is left to try, or you type
stop. Whatever is still running is stopped at once and its result is not kept.
"""
import json
import pathlib
import re
import threading
import time
from dataclasses import dataclass, field

from aucam import CampaignController, LaunchPriority, LaunchRequest, PolicyResult
from aucam.scheduler import FIFOSchedulingPolicy

from agents.setup_llm import MESH_NUMBERS
from campaign import calls
from campaign.aucam_run import CLAIMS, CPUS, LIMITS, STAGES
from campaign.books import Budget
from controller import controller_llm as C
from controller.campaign_log import CampaignLog, check_lines, finished_line, stage_word
from core import loading
from core import processes
from core import runlog
from core import scoring
from core.schemas import JobSpec, ResultRecord, RunSettings, StageRecord
from stages.launch import RESULT_STAGE, finalize_result

MESH_SETTINGS = MESH_NUMBERS + ("fidelity", "max_nodes")            # changing one of these means another mesh

# the reason the campaign or round ended -> who ended the designs it cut off, and why (ended.json, the live view)
ENDED_BY = {"requirements_met": ("code", "the design goal was met"),
            "llm_end_round": ("LLM", "it ended the round"),
            "compute_exhausted": ("code", "the budget was used up"),
            "stopped_by_user": ("you", "you stopped the campaign"),
            "no_further_work": ("code", "there was nothing left to try")}
DECIDERS = {"llm": "LLM", "rules": "rules", "code": "code"}


# ---------------- decisions and state ----------------
@dataclass
class Action:
    """What is done after a stage."""
    kind: str                  # next, rerun, stop, done (and in the llm log: none, defaults, continue)
    stage: str | None = None   # next, rerun: the stage to launch
    hint: str | None = None
    why: str = ""


@dataclass(frozen=True)
class RoundInfo:
    """Which round of a session this campaign is."""
    number: int
    of: int                    # the most rounds of the session
    feedback: str = ""         # what the round before concluded and sent to the planner ("": none)


@dataclass
class DesignState:
    job: JobSpec
    launches: dict = field(default_factory=lambda: {s: 0 for s in STAGES})
    reruns: int = 0
    rule_fixed: set = field(default_factory=set)         # stages the rules have rerun once (mixed)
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
    inflight: str | None = None          # the stage of the launch that is queued or running for this design
    awaiting: dict | None = None         # the controller call that decides this design now
    refines: int = 0
    refining: bool = False               # a refine solve is in flight: if it fails the best solve stands
    refine_fidelity: str | None = None   # the level that refine solve was asked at
    finer_failed: bool = False           # a solve finer than the best one failed: a result near a limit then fails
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


def call_requests(broker):
    """The model calls asked for since the last poll, as the launches AuCaM makes of them (calls.py)."""
    return [LaunchRequest.make(r.type, LaunchPriority.CRITICAL, requester=f"model_call.{r.role}",
                               context={"campaign": broker.name, "call_id": r.id},
                               spending_limit=dict(r.limit), resources=dict(r.resources))
            for r in broker.take_new()]


CAMPAIGN_CUT = "the campaign's budget ran out or it was ending"      # not the fault of the launch
DROPPED_AFTER_S = 10        # how long AuCaM must be empty before a launch still waited for counts as dropped
BLOCKED_AFTER_S = 10        # how long a stage's model call may stay unstarted before it counts as blocked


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
    return CAMPAIGN_CUT


def read_script(path):
    try:
        return pathlib.Path(path).read_text()
    except (OSError, TypeError):
        return None


class StageController(CampaignController):
    """The controller of one round. See the module docstring."""
    # ---- settings: a mode file may change any of these ----
    mode = ""
    run_settings = dict(             # of every launch; what each one means is in schemas.RunSettings
        design_attempts=1, design_temperature=0.4, setup_attempts=1, setup_temperature=0.1, timeout_s=600,
        fidelity="coarse", solver_threads=4, cad_review_rounds=3, view=True)
    goal = 3                         # the run ends when this many designs meet every limit (--goal)
    max_rounds = 1                   # the most rounds of a session (--rounds); 1: the mode runs no rounds
    rerun_cap = 2                    # reruns of one design
    failure_limit = 4                # failed stages and missed limits after which a design gets no further launch
    design_hotter = 0.0              # added to the temperature of a design or setup launch, per rerun
    setup_hotter = 0.2
    stop_repeats = True              # stop a design whose rerun made the same script or chose the same faces again
    picture_review = True            # may the CAD picture review ask for rebuilds
    confirm_near_limit = True        # a result close to a limit needs a finer solve before it counts
    refine_margin = 0.20             # what counts as close, as a fraction of the limit
    model_decides = False            # a cloud model decides what follows a stage; the run then needs a budget
    splits_budget = False            # each round gets an equal share of what is left, instead of all of it
    cloud_reserve_usd = 0.005        # held back from a round for the model calls before the next one
    model_starts_launches = False    # the model says which waiting launch starts, instead of first in, first out
    max_designs = 0                  # most designs of a round, added ones included (--max-designs); 0: none are added
    round_check_every = 0            # mixed, llm: ask whether to end the round after this many failed designs (0: never)

    @classmethod
    def all_settings(cls):
        """Every setting of the mode, for the run log."""
        kinds = (bool, int, float, str, dict)
        return {k: getattr(cls, k) for k in dir(cls) if not k.startswith("_") and isinstance(getattr(cls, k), kinds)}

    # ---- what a mode says ----
    def after_failure(self, st, rec):
        raise NotImplementedError

    def after_solve(self, st, rec):
        raise NotImplementedError

    def step(self, obs, result):
        self._launch_first(result)

    def start_policy(self):
        """Which waiting launch AuCaM starts next."""
        return FIFOSchedulingPolicy()

    # ---- set up ----
    def __init__(self, jobs, *, workdir, name, goal=None, settings=None, round_check_every=None, spending=None,
                 echo=False, variant_planner=None, round_info=None, first_hints=None, earlier_scripts=(),
                 max_designs=None):
        """goal, settings, round_check_every, max_designs: in place of the mode's (settings: only the run settings that
        change). variant_planner: (history, advice) -> PlanItem for a design added during the round. round_info: the
        RoundInfo of a session's round (None: a campaign on its own). first_hints: design_id -> the hint of its first
        CAD launch (a design that starts from an earlier round's script). earlier_scripts: the CAD scripts that earlier
        rounds already supplied to the goal."""
        super().__init__(launch=[])
        if len({j.design_id for j in jobs}) != len(jobs):
            raise ValueError("two jobs have the same design_id")
        self.campaign_name = name
        self.settings = RunSettings.model_validate({**self.run_settings, **(settings or {})})
        if not self.picture_review:
            self.settings = self.settings.model_copy(update={"cad_review_rounds": 0})
        self.goal = goal or self.goal
        if round_check_every is not None:
            self.round_check_every = round_check_every
        if max_designs is not None:
            self.max_designs = max_designs
        self.variant_planner = variant_planner
        self.round = round_info
        self.round_no = round_info.number if round_info is not None else 1
        self.costs = Budget(spending, round_no=self.round_no)      # aucam_run gives it the ledger
        self.workdir = pathlib.Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.log = CampaignLog(self.workdir, self.mode, echo)

        # designs and launches
        self.first_hints = dict(first_hints or {})
        self.earlier_scripts = tuple(earlier_scripts)
        self.designs = {j.design_id: DesignState(job=j, parent=j.parent_ids[0] if j.parent_ids else None,
                                                 launch_hint=self.first_hints.get(j.design_id))
                        for j in jobs}
        self.pending: list[LaunchRequest] = []
        self.pending_ids: list[tuple] = []      # (design_id, stage) of each pending request
        self.signatures = set()                 # launches already made
        self.to_cancel = set()                  # design ids whose running stage gets AuCaM's CANCEL
        if jobs:                                # what the designs are scored against
            self.limits = C.limits_from_job(jobs[0])
            self.priorities = jobs[0].requirements.priorities.model_dump()

        # the campaign's state
        self.started = False
        self.ended = False
        self.end_reason = None
        self.stop = threading.Event()           # set when you type stop (keyboard.py)
        self.switch = processes.Switch()        # fired by _end: stops what is running
        self.broker = calls.Broker(self.switch, name)     # model calls waiting to become workflows (calls.py)
        self.lost = 0                           # completions that matched no design
        self.empty_since = None                 # since when AuCaM has held nothing while a design waits for a launch
        self.n_calls = self.fallbacks = 0       # model decisions, and those the model could not make

    def shutdown(self):
        """The round is over."""

    # ---- launching ----
    def _launch_settings(self, st, stage):
        """What the mode adds to its run settings for a launch."""
        return {}

    def _settings_for(self, st, stage, overrides=None):
        """The run settings of one launch: the mode's, what it adds now, then the launch's own."""
        changes = {**self._launch_settings(st, stage), **(overrides or {})}
        return RunSettings.model_validate({**self.settings.model_dump(), **changes}) if changes else self.settings

    def _hotter(self, st, stage):
        """The temperature of a rerun: a little higher each time."""
        if not st.reruns or stage == "solve":
            return {}
        now, more = ((self.settings.setup_temperature, self.setup_hotter) if stage == "setup" else
                     (self.settings.design_temperature, self.design_hotter))
        return {f"{stage}_temperature": round(min(now + more * st.reruns, 1.0), 3)}

    def _meshing_needs_gpu(self, settings):
        """Does a setup that only meshes again (the same faces) call a local model?"""
        return False

    def _request(self, st, stage, hint=None, priority=LaunchPriority.NORMAL, overrides=None, reuse=None):
        """reuse: a stage record whose faces this setup keeps, to mesh them again."""
        settings = self._settings_for(st, stage, overrides)
        if settings.solver_threads > CPUS:          # a claim over what the machine has would never start
            settings = settings.model_copy(update={"solver_threads": CPUS})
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
        resources = dict(CLAIMS[stage])      # design and setup claim the GPU their local model uses
        limit = dict(LIMITS[stage])
        if stage == "solve":
            resources["cpus"] = settings.solver_threads        # a solve claims the threads it runs with
        elif reuse is not None and not self._meshing_needs_gpu(settings):
            resources["gpus"] = 0       # it only meshes. Left out, AuCaM would fill in the GPU of the stage's claim
            # as good as no GPU time set aside. AuCaM drops a 0 and then holds the type's learned GPU time instead
            limit["gpu_hours"] = 1e-6
        return LaunchRequest.make(stage, priority, context=ctx, requester=f"controller.{self.mode}",
                                  spending_limit=limit, resources=resources)

    def _queue(self, st, stage, **kw):
        self.pending.append(self._request(st, stage, **kw))
        self.pending_ids.append((st.job.design_id, stage))

    def _launch_first(self, result):
        """The first launch of every design: its CAD creation."""
        if self.started or self.ended:
            return
        self.started = True
        result.launch_requests += [self._request(st, "design", hint=self.first_hints.get(d))
                                   for d, st in self.designs.items()]
        self.log.event([f"{d}  queued" + (f" (fix of {st.parent})" if st.parent else "") + f": {st.job.intent}"
                        for d, st in self.designs.items()])

    def decide(self, obs):
        """AuCaM's poll: hand over the queued launches and model calls, and say whether to end."""
        obs, result = obs or {}, PolicyResult()
        self.costs.observe(obs.get("budget"))              # what has_room() reads
        if self.stop.is_set():
            self._end("stopped_by_user")
        self.step(obs, result)
        result.launch_requests += self.pending
        self.pending, self.pending_ids = [], []
        result.launch_requests += call_requests(self.broker)     # every model call asked for becomes a workflow
        self._end_if_dropped(obs, result)
        self._end_if_blocked(obs)
        result.terminate = self.is_goal_reached()
        return result

    def _end_if_dropped(self, obs, result):
        """AuCaM drops a launch that the budget left cannot pay for, and does not report it. Such a design would be
        waited for forever. When AuCaM has nothing queued or running, and this poll hands it nothing, a design that
        still waits for a launch has lost it: the budget is used up."""
        waiting = [st for st in self.designs.values() if st.inflight and not st.terminal]
        queue = obs.get("queue_snapshot")
        empty = (queue is not None and queue.total_queued == 0 and not sum(obs.get("running", {}).values())
                 and not result.launch_requests)
        if not (waiting and empty):
            self.empty_since = None
            return
        if self.empty_since is None:
            self.empty_since = time.monotonic()
        if time.monotonic() - self.empty_since < DROPPED_AFTER_S:
            return
        for st in waiting:                      # the launch never ran
            st.launches[st.inflight] -= 1
            st.inflight = None
        self.log.both("no room in the budget for: " + ", ".join(st.job.design_id for st in waiting))
        self._end("compute_exhausted")          # does nothing if the round had already ended, such as by stop
        for st in waiting:
            if not st.terminal:
                self._settle(st, why=self.end_reason)

    def _end_if_blocked(self, obs):
        """A running stage holds its whole limit, so what is left may not pay for a model call it asks for. AuCaM then
        keeps the call queued until a workflow gives budget back. When every running stage waits for such a call and
        no call runs, none will: the budget is used up."""
        running = obs.get("running", {})
        stages = sum(running.get(s, 0) for s in STAGES)
        if self.ended or not stages or sum(running.values()) > stages:      # over, or nothing runs, or a call does
            return
        if len(self.broker.unstarted(BLOCKED_AFTER_S)) < stages:
            return
        self.log.both("no room in the budget for the model calls of the running stages")
        self._end("compute_exhausted")          # stops the stages that wait, and their designs are settled

    def cancel_reason(self, design_id):
        """Why a stage of this design must not run (the stage functions ask once, before they start): the campaign
        has ended, or the design was discarded or cancelled. None: it may."""
        st = self.designs.get(design_id)
        if self.ended:
            return f"campaign ended: {self.end_reason}"
        return "cancel requested" if st is not None and (st.discarded or st.cancelled) else None

    # ---- a stage ended ----
    def on_complete(self, result):
        super().on_complete(result)
        score = result.final_score if isinstance(result.final_score, dict) else {}
        if self.costs.ledger is not None:
            cancelled = score.get("design_id") in self.to_cancel
            why = "the design was discarded" if cancelled else aucam_cancel_reason(result)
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
            if st.discarded:
                st.last_failure = None              # it was cancelled, whatever failed before
                self._settle(st, why="the LLM cancelled this design")
                return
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
        """The design ends with its best solve, else with `base` (AuCaM cancelled its stage, or it crashed)."""
        st.last_failure = base
        st.closer = ("AuCaM", "it cancelled the stage") if cancelled else ("code", "the stage crashed")
        self.log.record({"design_id": st.job.design_id, "after": None, "decider": "AuCaM" if cancelled else "crash",
                         "action": {"kind": "stop", "stage": None, "hint": False, "why": base.error}})
        self.log.both(f"{st.job.design_id}  stopped: {str(base.error)[:200]}")
        if st.refining and not self.ended and CAMPAIGN_CUT not in str(base.error):
            self._finer_solve_failed(st, st.refine_fidelity)
        self._settle(st)

    def _advance(self, st, rec):
        st.records.append(rec)
        st.local_tokens += rec.spend.local_tokens
        self.log.say(check_lines(st.job.design_id, rec))        # what the checks on this stage found
        if rec.status != "cancelled":
            self.log.event(finished_line(rec, C.limits_from_job(st.job)))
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
            return self._settle(st, rec)
        if self._failure_limit_hit(st, rec):
            return self._stop_design(st, rec)
        if rec.status == "failed":
            return self._failure(st, rec)
        {"design": self._design_succeeded, "setup": self._setup_succeeded,
         "solve": self._solve_succeeded}[rec.stage](st, rec)

    def _failure_limit_hit(self, st, rec):
        """Count a failure event (a failed stage, or a solve that misses a limit) on this design alone, for its whole
        life. True once it has had failure_limit of them."""
        metrics = (rec.result or {}).get("metrics") if rec.stage == "solve" and rec.status == "success" else None
        report = scoring.check(metrics, C.limits_from_job(st.job), rec.fidelity) if metrics else {"limits": []}
        st.failure_events += rec.status == "failed" or not all(c["ok"] for c in report["limits"])
        return st.failure_events >= self.failure_limit

    def _stop_design(self, st, rec):
        """No further launch for this design: it ends with its best solve (the one just made counts)."""
        if rec.stage == "solve" and rec.status == "success":
            self._note_solve(st, rec)
        elif rec.status == "failed":
            st.last_failure = ResultRecord.model_validate(rec.result)
            if st.refining:
                self._finer_solve_failed(st, rec.fidelity)
        why = f"{st.failure_events} failure events: the design is stopped"
        self._log(st, rec, Action("stop", why=why), decider="code")
        self._settle(st, rec)

    def _design_succeeded(self, st, rec):
        """A valid design: on to the face setup, unless the rerun made the same script again."""
        if rec.script_sha in st.failed_shas and self.stop_repeats:
            self._log(st, rec, Action("stop", why="repeated_design: the rerun made the same script again"))
            return self._finish(st, st.last_failure)
        st.design, st.setup, st.failed_choices, st.failed_resolve = rec, None, [], None
        st.remeshing = False
        self._log(st, rec, Action("next", "setup", why="design succeeded"))
        self._queue(st, "setup", priority=LaunchPriority.HIGH)

    def _setup_succeeded(self, st, rec):
        """The code check accepted the face choice: on to the solve, unless it already failed on this design."""
        if rec.choice in st.failed_choices and self.stop_repeats:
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
        st.refining, st.failed_resolve = False, None
        self._note_solve(st, rec)
        self.after_solve(st, rec)

    def _failure(self, st, rec):
        st.last_failure = ResultRecord.model_validate(rec.result)
        if st.refining and rec.stage in ("setup", "solve"):
            return self._refine_failed(st, rec)
        st.remeshing = False
        if rec.reason == "simulation" and rec.choice is not None:
            st.failed_choices.append(rec.choice)
        return self.after_failure(st, rec)

    # ---- what can follow ----
    def _keep(self, st, rec):
        """The result of this solve stands."""
        self._log(st, rec, Action("done", why="simulation ran"))
        self._settle(st, rec)
        if self.round is not None:      # a session's round stops once it has what earlier rounds did not supply
            self._check_goal()

    def _retry_hint(self, st, stage, hint):
        """The hint of a retried CAD launch, with what the design's first launch was told (a fix of another design,
        an earlier round's script), so the retry does not forget why the design was made. A retry that shows no
        script of its own (a cut-off reply) gets the first hint as it was, script included."""
        first = st.launch_hint
        if stage != "design" or not first:
            return hint
        if "```" in (hint or ""):                   # one script only: the one to work from
            text = re.sub(r"```.*?```\n?", "", first, flags=re.S).strip()
            first = loading.fill(loading.prompt("builder", "rerun_earlier_instructions"), instructions=text)
        return "\n\n".join(x for x in (first, hint) if x)

    def _rerun(self, st, rec, stage, hint, overrides=None, priority=LaunchPriority.NORMAL, hotter=False):
        """Retry `stage` of a failed design: clear what the stage replaces and queue the launch. hotter: with the
        temperature step of a rerun."""
        st.reruns += 1
        if stage == "design":
            if rec.reason == "builder_length":
                overrides = {**(overrides or {}), "think": False}       # its reply ran out of room
            sha = rec.script_sha if rec.stage == "design" else (st.design.script_sha if st.design else None)
            if sha:
                st.failed_shas.add(sha)
            st.design = st.setup = None
        elif stage == "setup":
            st.setup = None
        if hotter:
            overrides = {**self._hotter(st, stage), **(overrides or {})}
        reuse = None
        if (stage == "solve" and st.setup is not None
                and any((overrides or {}).get(k) is not None for k in MESH_SETTINGS)):
            stage, reuse, st.remeshing = "setup", st.setup, True        # another mesh is made in setup
        self._queue(st, stage, hint=self._retry_hint(st, stage, hint), priority=priority, overrides=overrides,
                    reuse=reuse)

    def _settle(self, st, rec=None, why=None):
        """Finish a design from what it has: its best solve, else a cancelled stage record, else its last
        failure, else a cancelled record."""
        self._drop_question(st)
        if st.best_solve is not None:
            base = ResultRecord.model_validate(st.best_solve.result)
        elif rec is not None and rec.status == "cancelled" and rec.result:
            base = ResultRecord.model_validate(rec.result)
        elif st.last_failure is not None:
            base = st.last_failure
        else:
            base = self._cancelled_result(st, why or self.end_reason or "ended")
        self._finish(st, base, "discarded" if st.discarded else None)

    # ---- a result near a limit ----
    def _note_solve(self, st, rec):
        """Keep the solve of the finest mesh as the design's result (the latest at a tie)."""
        b, rank = st.best_solve, C.FIDELITY_RANK
        if b is None or rank.get(rec.fidelity, 0) >= rank.get(b.fidelity, 0):
            if b is not None and rank.get(rec.fidelity, 0) > rank.get(b.fidelity, 0):
                st.finer_failed = False
            st.best_solve = rec

    def _confirmed(self, st):
        """Is the best solve's mesh fine enough to trust a result near a limit?"""
        return C.next_fidelity(st.best_solve.fidelity) is None

    def _margin(self, st):
        """The margin the design's best solve must clear to be trusted, or None: the mode does not ask for it, there is
        no solve, or it is confirmed."""
        if not self.confirm_near_limit or st.best_solve is None or self._confirmed(st):
            return None
        return self.refine_margin

    def _near(self, st):
        """The limits the best solve is too close to for a verdict; empty: none."""
        margin = self._margin(st)
        if margin is None or st.discarded:
            return ()
        return C.near_limits((st.best_solve.result or {}).get("metrics") or {}, C.limits_from_job(st.job), margin)

    def _solve_finer(self, st, rec):
        """The same design and faces, one level finer. Not counted as one of the model's refines."""
        finer = C.next_fidelity(st.best_solve.fidelity)
        why = f"close to the {' and '.join(self._near(st))} limit: solving again at {finer}"
        self._log(st, rec, Action("next", "setup", why=why), decider="code")
        self.log.event(f"{st.job.design_id}  {why}")
        st.refining, st.remeshing, st.refine_fidelity = True, True, finer
        self._queue(st, "setup", priority=LaunchPriority.HIGH, overrides={"fidelity": finer}, reuse=st.best_solve)

    def _refine_failed(self, st, rec):
        """A re-solve failed: the design ends on its best earlier solve (_finish fails it when that is near a limit)."""
        st.refining = st.remeshing = False
        self._finer_solve_failed(st, rec.fidelity)
        self._log(st, rec, Action("done", why="the finer solve failed"))
        self._settle(st, rec)
        if self.round is not None:
            self._check_goal()                   # an earlier result far from every limit counts now

    def _finer_solve_failed(self, st, fidelity):
        """A solve above the best one's level did not finish: stop waiting for it."""
        b, rank = st.best_solve, C.FIDELITY_RANK
        if b is not None and rank.get(fidelity, 0) > rank.get(b.fidelity, 0):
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
            st.result.warnings = [*st.result.warnings, "a finer solve failed: the result is from an earlier mesh"]

    def _fail_unconfirmed(self, st):
        """A result near a limit whose finer solve failed is a failure. Its numbers are kept."""
        near = self._near(st)
        if st.result.status != "success" or not st.finer_failed or not near:
            return
        why = st.last_failure.error if st.last_failure is not None else None
        error = f"close to the {' and '.join(near)} limit, and the finer solve failed" + (f": {why}" if why else "")
        st.result = st.result.model_copy(update={"status": "failed", "reason": "unconfirmed", "error": error[:1500]})

    @staticmethod
    def _same_model(a, b):
        """Two solves of one design and one face choice: only their meshes differ."""
        return a.step_path == b.step_path and a.choice == b.choice

    def _setup_of(self, st, rec):
        """The setup that chose the faces of this record (a solve, or another meshing of them)."""
        return next((r for r in reversed(st.records) if r.stage == "setup" and r.status == "success"
                     and self._same_model(r, rec)), rec)

    # ---- a design is over ----
    def _finish(self, st, base, disposition=None):
        st.result = finalize_result(base, st.records)
        st.terminal = True
        self._fail_unconfirmed(st)
        status = st.result.status
        st.disposition = disposition or {"success": "kept"}.get(status, status)
        self._mark_unconfirmed(st)
        d = self.workdir / st.job.design_id
        d.mkdir(parents=True, exist_ok=True)
        who, why = self._who_ended(st)
        (d / "ended.json").write_text(json.dumps({"by": who, "why": why}))     # before result.json: the view reads both
        (d / "result.json").write_text(st.result.model_dump_json(indent=2))
        best = st.best_solve
        runlog.write("design_settled", round=self.round_no, design_id=st.job.design_id, disposition=st.disposition,
                     ended_by=who, status=status, stage=st.result.stage, reason=st.result.reason, error=st.result.error,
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
            reason="cancelled" if st.discarded else f"campaign_{why}",
            error=why if st.discarded else f"the campaign ended ({why}) before {stage}")

    def _log(self, st, rec, action, decider=None):
        """Log a decision of the rules or the code, and remember it as the last one on this design."""
        st.closer = (DECIDERS.get(decider, "code"), action.why)
        self.log.action(st, rec, action, decider)

    # ---- the round is over ----
    def all_terminal(self):
        return all(st.terminal for st in self.designs.values())

    def is_goal_reached(self):
        """AuCaM ends the campaign when this is true."""
        return self.all_terminal()

    def _rows(self):
        """One row per design, for scoring."""
        return [{"design_id": did, "status": "success" if st.best_solve is not None else "none",
                 "metrics": ((st.best_solve.result or {}).get("metrics") or {}) if st.best_solve is not None else {},
                 "discarded": st.discarded, "near_limit": list(self._near(st))} for did, st in self.designs.items()]

    def _scripts(self):
        """design_id -> the CAD script behind its result."""
        return {d: read_script(st.best_solve.script_path) for d, st in self.designs.items()
                if st.best_solve is not None}

    def _check_goal(self):
        """After every solve: do enough designs meet every limit? Then the campaign ends."""
        if self.ended:
            return True
        n = C.goal_count(self._rows(), self.limits, self.priorities, self._scripts(), self.earlier_scripts)
        runlog.write("goal_check", round=self.round_no, meet_every_limit=n, needed=self.goal)
        if n >= self.goal:
            self._end("requirements_met")
            return True
        return False

    def _drop_question(self, st):
        """The model is not asked about this design any more (mixed, llm)."""

    def _drop_questions(self):
        """The model is not asked anything any more (mixed, llm)."""

    def _end(self, why):
        """No new launches: pending launches and open decisions are dropped, what is running is stopped at once, and
        every design is settled: those that are running in _advance, when their stage reports that it was stopped."""
        if self.ended:
            return
        self.ended, self.end_reason = True, why
        runlog.write("round_end", round=self.round_no, reason=why,
                     running=[d for d, st in self.designs.items() if st.inflight])
        self.switch.stop_now(why)
        word = "Round" if self.round is not None else "Campaign"      # AuCaM's campaign runs all the rounds
        n = self.goal
        said = {"llm_end_round": "the LLM ended the round.",
                "requirements_met": f"{n} design{'s meet' if n > 1 else ' meets'} every limit.",
                "compute_exhausted": "the budget AuCaM tracks is used up.",
                "stopped_by_user": "you asked to stop.",
                "no_further_work": "every design is finished, the goal is not met, and the LLM has nothing more "
                                   "to try."}.get(why, f"{why}.")
        open_launches = sum(bool(st.inflight) for st in self.designs.values()) - len(self.pending_ids)
        self.log.both(f"{word} ends: {said}"
                      + (f" Unfinished launches stopped: {open_launches}." if open_launches > 0 else ""))
        for did, stage in self.pending_ids:
            d = self.designs[did]
            d.inflight = None
            d.launches[stage] -= 1
        self.pending, self.pending_ids = [], []
        self._drop_questions()
        for st in self.designs.values():
            st.awaiting = None
            if st.terminal:
                continue
            if st.inflight:
                st.cancelled = True
            else:
                self._settle(st, why=why)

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

    def get_summary(self):
        return {"mode": self.mode, "decisions": len(self.log.decisions), "unmatched_completions": self.lost,
                "controller_calls": self.n_calls, "fallbacks": self.fallbacks, "end_reason": self.end_reason,
                "designs": {did: {"status": st.result.status if st.result else None,
                                  "reason": st.result.reason if st.result else None,
                                  "disposition": st.disposition,
                                  "launches": dict(st.launches), "reruns": st.reruns}
                            for did, st in self.designs.items()}}
