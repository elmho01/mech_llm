"""Mode llm: a cloud model has full control. mixed_mode.py builds on this file and changes only what differs.

LLMMode. At a decision point (a failure, a solve, a free GPU slot, the start) code builds the snapshot the model reads,
checks every action it returns (controller_llm.validate_actions) and applies the valid ones: keep, rerun, refine,
launch_variant, cancel, end_round. The calls run on worker threads (controller_calls.py) and step() collects the answers
on a later poll, so the campaign never waits on the network. A late, failed or unreadable answer leaves the run
unchanged (_fallback). A fresh variant's instructions are written by the planner, on a worker thread too.

LLMStartPolicy. A separate, small question: which of the waiting launches start now.
"""
import asyncio
import concurrent.futures
import json
import time

from aucam import CampaignDecision, LaunchPriority
from aucam.scheduler import FIFOSchedulingPolicy

from agents.setup_llm import MESH_NUMBERS, MESH_RANGES
from campaign import calls
from controller import controller_llm as C
from controller import controller_prompts as P
from controller.base import Action, DesignState, StageController, read_script
from controller.campaign_log import parts
from controller.controller_calls import ModelCalls
from controller.rules_mode import rules_action
from core import llm
from core import scoring
from core.value_table import STAGES, cpu_threads, local_model_limit
from stages.launch import design_hint, length_hint, retry_prompt, setup_hint

# what the model may set per launch: [lowest, highest]
BOUNDS = {"design_attempts": [1, 3], "design_temperature": [0.0, 1.0], "setup_attempts": [1, 3],
          "setup_temperature": [0.0, 1.0], "seed": [0, 2147483647], "timeout_s": [60, 600], "cad_review_rounds": [0, 3]}
# a result near a limit is confirmed when two solves agree on every limit and the finer has CONFIRM_NODE_RATIO times the
# nodes. After UNCONFIRMED_REFINE_CAP re-solves without this it stays unconfirmed
CONFIRM_NODE_RATIO = 1.5
UNCONFIRMED_REFINE_CAP = 2


def _priority(name):
    if name == "high":
        return LaunchPriority.HIGH
    if name == "low":
        return getattr(LaunchPriority, "LOW", LaunchPriority.NORMAL)
    return LaunchPriority.NORMAL


def _fix_order(call):
    """The ids of the fix candidates the model was shown at this call, closest first."""
    return [x["design"] for x in (call.get("snapshot") or {}).get("fix_candidates") or []]


class LLMMode(ModelCalls, StageController):
    # ---- settings (the others are in base.py) ----
    mode = "llm"
    run_settings = {**StageController.run_settings, "setup_attempts": 2, "model_checks_setup": True}
    bounds = {**BOUNDS, **{k: list(v) for k, v in MESH_RANGES.items()}}
    max_rounds = 3
    model_decides = True
    stop_repeats = False
    model_starts_launches = True
    picks_first_settings = True      # the model sets the first launches' settings before anything starts
    capped = False                   # do rerun_cap, refine_cap and fix_cap apply, and must a variant wait for a GPU slot
    refine_cap = 2                   # refines of one design
    fix_cap = 2                      # variants made from one design
    # guards of the model calls
    decide_timeout_s = 45            # how long a decision may take before the fallback
    max_decisions = 300              # past it, decisions take the fallback
    max_designs = 50                 # variants included
    idle_cooldown_s = 15             # least time between questions about a free slot while something runs
    plan_timeout_s = 90              # the planner's call for a fresh variant
    plan_failure_cap = 3             # planner failures in a row after which there are no more fresh variants

    def __init__(self, jobs, **options):
        """options: as in StageController."""
        super().__init__(jobs, **options)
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

        # the calls of the model
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="controller")
        self.calls = []                         # in flight
        self.start_call = self.idle_call = self.round_call = None
        self.ready = not self.picks_first_settings      # else wait for the start call's settings
        self.defaults = {}                      # stage -> settings the start call chose
        self.next_round_check = self.round_check_every  # failed designs at the next question
        self.last_idle = 0.0

        # new designs
        self.variant_n = 0                      # variants added so far, for their seeds
        self.n_plans = 0
        self.plan_failures = 0                  # in a row

    def shutdown(self):
        """Release the worker threads. A call still waiting on the network ends at its own time limit."""
        self.pool.shutdown(wait=False, cancel_futures=True)

    def step(self, obs, result):
        self._cancel_discarded(obs, result)
        self._collect()
        self._begin()
        if self.ready:
            self._launch_first(result)
        self._ask_round_check()      # before _idle_check: a question in flight keeps the round open
        self._idle_check()

    def start_policy(self):
        return LLMStartPolicy(self)

    def _system_prompt(self):
        return P.system_prompt(self.model_starts_launches, self.round is not None, fix_cap=self.fix_cap,
                               refine_margin_pct=round(100 * self.refine_margin),
                               cad_review_rounds=self.settings.cad_review_rounds)

    def is_goal_reached(self):
        return self.ended and self.all_terminal()       # it ends on the goal, compute out or no further work (_end)

    # ---- launching ----
    def _launch_settings(self, st, stage):
        return self.defaults.get(stage, {})

    def _meshing_needs_gpu(self, settings):
        return (self.settings.model_checks_setup
                and llm.role_settings("setup_check", settings.profile)["placement"] == "local")

    def _cancel_discarded(self, obs, result):
        """AuCaM's CANCEL for the running stages of the designs the model cancelled."""
        stages = {w for w, t in (obs.get("wf_types") or {}).items() if t in STAGES}
        for w, report in (obs.get("live_reports") or {}).items():
            if w in stages and isinstance(report.score, dict) and report.score.get("design_id") in self.to_cancel:
                result.decisions[w] = CampaignDecision.CANCEL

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
                reason = st.result.reason or ("discarded" if st.discarded else "failed")
                out.append({"design": did, "stage": st.result.stage, "reason": reason})
        return out

    def _may_end_round(self):
        """May the model end the round now? Only with a result or a failure to judge."""
        return self.round is not None and any(
            d.terminal or d.best_solve is not None or d.last_failure is not None for d in self.designs.values())

    def _round_state(self):
        """The round as the controller model is shown it."""
        if self.round is None:
            return None
        designs = self.designs.values()
        out = {"number": self.round.number, "of": self.round.of,
               "designs_finished": sum(st.terminal and st.result is not None for st in designs),
               "failed_or_missed": len(self._failed_designs()),
               "launches": sum(sum(st.launches.values()) for st in designs),
               "failed_launches": sum(r.status == "failed" for st in designs for r in st.records),
               "design_failure_limit": self.failure_limit}
        if self.round.feedback:
            out["previous_round_feedback"] = self.round.feedback
        return out

    def _ask_round_check(self):
        """After every round_check_every failed or missed designs (0: never) the model is asked outright whether to end
        this round. Code only decides when to ask."""
        every = self.round_check_every
        if (not every or self.ended or not self.started or self.round_call is not None or self.round is None
                or self.round.number >= self.round.of):        # after the last round nothing follows
            return
        failed = len(self._failed_designs())
        if failed < self.next_round_check:
            return
        self.next_round_check = failed + every
        snap = self._snapshot(None, None, "round")
        del snap["legal"], snap["setting_bounds"]          # the answer is yes or no, not actions
        call, why = self._start_call("round", None, snap, C.RoundCheckIn)
        if call is None:
            self.log.event(f"LLM: could not be asked whether to end the round ({why})")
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
            return self.log.llm(None, None, call, reply, err, f"fallback: {perr}", [], [],
                                action=Action("continue", why="the round goes on"))
        end, why = answer
        call["raw"] = {"end_round": end, "why": why}
        self.log.llm(None, None, call, reply, err, "llm", [{"action": "end_round", "why": why}] if end else [], [],
                      action=None if end else Action("continue", why=f"go on: {why}" if why else "go on"))
        if end:
            self._end("llm_end_round")

    # ---- a stage ended ----
    def after_failure(self, st, rec):
        self._ask(st, rec)

    def after_solve(self, st, rec):
        if self._check_goal():
            self._log(st, rec, Action("done", why="requirements met: the campaign ends"), decider="code")
        else:
            self._ask(st, rec)

    def _refine_failed(self, st, rec):
        """Remember what failed, for the model. The best earlier solve stands."""
        if "mesh too fine" in (rec.error or "") and rec.settings.max_nodes:
            st.node_floor = rec.settings.max_nodes
        error = rec.error or rec.reason or ""
        # of "mesh too fine" keep the node counts only: the rest of that text blames short edges
        error = error.split(". ")[0] if "mesh too fine" in error else error[-300:]
        st.failed_resolve = {"times": (st.failed_resolve or {}).get("times", 0) + 1, "fidelity": rec.fidelity,
                             "max_nodes": rec.settings.max_nodes, "error": error}
        if self.settings.model_checks_setup:
            st.failed_resolve["mesh"] = {k: getattr(rec.settings, k) for k in MESH_NUMBERS}
        super()._refine_failed(st, rec)
        self._check_goal()                       # the earlier result counts now

    # ---- the cloud controller: reading the state ----
    def _budget(self):
        """The budget as the controller model sees it: the money and compute, and the decisions it has left."""
        return {**self.costs.snapshot(), "decisions_left": max(0, self.max_decisions - self.n_calls)}

    def _resources(self):
        """The machine as the model sees it: what is running and the limits."""
        in_flight = {s: sum(1 for d in self.designs.values() if d.inflight == s) for s in STAGES}
        if self.model_starts_launches:           # its prompt speaks of local_model_limit, not gpu_slots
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
        """The designs as the model reads them."""
        rows = super()._rows()
        for row in rows:
            st = self.designs[row["design_id"]]
            b = st.best_solve
            row.update(state=self._state(st), fidelity=b.fidelity if b is not None else None,
                       warnings=len(b.warnings) if b is not None else 0, parent=st.parent,
                       failed_resolve=st.failed_resolve)
            if self.settings.model_checks_setup:       # node counts say how fine a result is, in place of fidelity
                nodes = b.mesh.get("n_nodes") if b is not None else None
                row.update(nodes=nodes, nodes_to_confirm=round(CONFIRM_NODE_RATIO * nodes) if nodes else None,
                           no_more_re_solves=b is not None and not self._may_solve_finer(st))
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
        return {"kind": kind, "mesh_settings": self.settings.model_checks_setup,
                "trigger": st.job.design_id if st is not None else None, "ended": self.ended,
                "gpu_free": self._gpu_free(), "caps_apply": self.capped, "end_round": self._may_end_round(),
                "n_designs": len(self.designs) + len(self._planning()), "budget_left": self.costs.has_room(),
                "bounds": self.bounds,
                "caps": {"rerun_cap": self.rerun_cap, "refine_cap": self.refine_cap, "fix_cap": self.fix_cap,
                         "max_designs": self.max_designs},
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
            "reruns": st.reruns, "rerun_cap": self.rerun_cap, "refines": st.refines,
            "refine_cap": self.refine_cap, "launches": dict(st.launches), "local_tokens": st.local_tokens,
            "failed_choices": st.failed_choices[-3:], "failed_scripts": len(st.failed_shas), "parent": st.parent,
            "refine_needs_max_nodes_above": st.node_floor,
            "history": [{"stage": r.stage, "launch_no": r.launch_no, "status": r.status, "reason": r.reason,
                         "fidelity": r.fidelity, "seconds": round(sum(r.seconds.values()), 1)}
                        for r in st.records[-6:]]}
        return out

    def _snapshot(self, st, rec, kind, idle=None):
        if st is not None:
            focus = self._focus(st, rec)
        elif kind == "round":
            focus = {"round_check": "end this round now, or go on?",
                     "failed_or_missed_designs": self._failed_designs()}
        else:
            focus = {"idle": idle}
        return C.build_snapshot(
            kind=kind, focus=focus, rows=self._rows(), limits=self.limits, priorities=self.priorities,
            goal_k=self.goal, budget=self._budget(),
            resources=self._resources(), legal=C.legal_actions(self._view(st, kind)), bounds=self.bounds,
            brief=self.brief, round_info=self._round_state())

    # ---- decision points ----
    def _verdict(self, rec):
        metrics = (rec.result or {}).get("metrics") or {}
        return tuple(c["ok"] for c in scoring.check(metrics, self.limits)["limits"])

    def _model_solves(self, st):
        """The successful solves of the best solve's design and faces, the coarsest mesh first."""
        b = st.best_solve
        found = [r for r in st.records if r.stage == "solve" and r.status == "success" and self._same_model(r, b)]
        return sorted(found, key=lambda r: r.mesh.get("n_nodes", 0))

    def _confirmed(self, st):
        """The finest mesh and one with far fewer nodes (CONFIRM_NODE_RATIO) agree on every limit."""
        solves = self._model_solves(st)
        if len(solves) < 2:
            return False
        fine = solves[-1]
        coarser = [r for r in solves[:-1]
                   if fine.mesh.get("n_nodes", 0) >= CONFIRM_NODE_RATIO * r.mesh.get("n_nodes", 0)]
        return bool(coarser) and self._verdict(coarser[-1]) == self._verdict(fine)

    def _may_solve_finer(self, st):
        """Not after UNCONFIRMED_REFINE_CAP re-solves of this design and faces."""
        return len(self._model_solves(st)) <= UNCONFIRMED_REFINE_CAP

    def _note_solve(self, st, rec):
        """The finer mesh of the same design and faces wins; other faces replace the result."""
        b, nodes = st.best_solve, rec.mesh.get("n_nodes", 0)
        same = b is not None and self._same_model(rec, b)
        if not same or nodes >= b.mesh.get("n_nodes", 0):
            if b is not None and (not same or nodes > b.mesh.get("n_nodes", 0)):
                st.finer_failed = False
            st.best_solve = rec

    def _finer_solve_failed(self, st, fidelity):
        if st.best_solve is not None:
            st.finer_failed = True

    def _ask(self, st, rec):
        kind = "failure" if rec.status == "failed" else "solve"
        st.awaiting = {"placeholder": True, "dropped": False}      # so that the snapshot shows it as deciding
        call, why = self._start_call("stage", st, self._snapshot(st, rec, kind), self._reply_form(), rec=rec)
        if call is None:
            return self._fallback(st, rec, why)
        if kind == "failure":
            w = rules_action(st, rec, self.rerun_cap)
            call["rules_would"] = {"kind": w.kind, "stage": w.stage, "why": w.why}
        else:
            call["rules_would"] = {"kind": "done", "stage": None, "why": "simulation ran"}
        st.awaiting = call
        return None

    def _fallback(self, st, rec, why, call=None, reply=None, err=None, applied=(), rejected=()):
        """The model could not decide: a failed design ends with its failure, and a solve stands."""
        self.fallbacks += 1
        st.awaiting = None
        action = Action("stop" if rec.status == "failed" else "done", why=f"left unchanged: {why}")
        self.log.llm(st, rec, call, reply, err, f"fallback: {why}"[:160], list(applied), list(rejected), action=action)
        st.closer = ("code", "the LLM gave no usable answer")
        self._settle(st, rec)

    def _reply_form(self):
        """The response schema of an action reply. None here: with the mesh numbers the form is past what the API accepts
        (400 Schema is too complex), so the prompt states the format and validate_actions checks each action."""
        return None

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
            return self.log.llm(st, rec, call, reply, err, "llm", applied, rejected)
        did = st.job.design_id
        if any(isinstance(r["action"], dict) and r["action"].get("design_id") == did for r in rejected):
            return self._fallback(st, rec, "an action on this design was not valid", call, reply, err, applied, rejected)
        # a valid reply with no action for this design: a solve stands, a failure ends the design
        if kind == "solve":
            why = "the LLM's reply had no action for this design: the solve stands"
        else:
            why = "the LLM's reply had no retry for this design: it ends with its failure"
            cap = self.rerun_cap
            if self.capped and st.reruns >= cap:
                why += f" (all {cap} of its retries were used)"
        self.log.llm(st, rec, call, reply, err, "llm", applied, rejected,
                      action=Action("done" if kind == "solve" else "stop", why=why))
        st.closer = ("code", why)
        return self._settle(st, rec)

    def _resolve_start(self, call, reply, err):
        self.start_call = None
        if reply is None:
            parsed, note, bad = {}, err, True
        else:
            try:
                parsed, note = C.parse_start(reply.text, self.bounds)
            except Exception as e:                 # a reply that cannot be checked is never asked again
                parsed, note = {}, f"{type(e).__name__}: {e}"[:300]
            call["raw"] = parsed
            bad = not parsed and note is not None
        if bad:
            self.fallbacks += 1
        for stage, s in parsed.items():         # no fidelity levels, and a solve has no mesh to set
            for k in ("fidelity",) + (MESH_NUMBERS if stage == "solve" else ()):
                s.pop(k, None)
        self.defaults = parsed
        self.ready = True
        self.log.llm(None, None, call, reply, err, f"fallback: {note}" if bad else "llm",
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
        self.log.llm(None, None, call, reply, err, decider, applied, rejected)
        if not applied and self._quiet():
            self._end("no_further_work")

    def _gpu_slots(self):
        """How many design or setup launches may run at once: the GPU slots of the machine."""
        return max(1, int(self.table["capacity"].get("gpus", 1)))

    def _gpu_free(self):
        """Is a GPU slot free: fewer design and setup launches running or queued than slots."""
        busy = sum(1 for d in self.designs.values() if d.inflight in ("design", "setup"))
        return busy + len(self._planning()) < self._gpu_slots()

    # ---- idle trigger and the start call ----
    def _begin(self):
        """picks_first_settings: one call for the first-launch settings before anything launches."""
        if self.ready or self.start_call is not None or self.ended:
            return
        names = set(C.LLMSettingsIn.model_fields) - {"fidelity"}
        snap = C.build_start_snapshot(
            brief=self.brief, limits=self.limits, budget=self._budget(), resources=self._resources(),
            defaults={k: v for k, v in self.settings.model_dump().items() if k in names},
            bounds=self.bounds, n_designs=len(self.designs), goal_k=self.goal,
            round_info=self._round_state() if self.round is not None and self.round.feedback else None)
        call, why = self._start_call("start", None, snap, C.start_schema())
        if call is None:
            self.fallbacks += 1
            self.ready = True
            self.log.llm(None, None, None, None, why, f"fallback: {why}", [], [],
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
        if n_gpu < self._gpu_slots() and len(self.designs) + len(self._planning()) < self.max_designs:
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
        if not quiet and now - self.last_idle < self.idle_cooldown_s:
            return
        self.last_idle = now
        call, why = self._start_call("idle", None, self._snapshot(None, None, "idle", idle=groups), self._reply_form())
        if call is None:
            self.fallbacks += 1
            self.log.llm(None, None, None, None, why, f"fallback: {why}", [], [])
            if quiet:
                self._end("no_further_work")
            return
        self.idle_call = call

    # ---- applying actions ----
    def _apply(self, st, rec, a):
        """Do one validated action. Returns None, or the reason it could not be done. st and rec are the design
        and the stage record being decided (None for an idle decision)."""
        if a.get("settings") and self.settings.model_checks_setup:
            a["settings"].pop("fidelity", None)
        kind, over = a["action"], (a.get("settings") or None)
        prio = _priority(a.get("priority"))
        if self.ended and kind not in ("keep", "cancel"):
            return "the campaign has ended"
        if kind == "end_round":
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

    def _repeats_launch(self, st, stage, over, hint):
        """True when an identical launch was already made. Without stop_repeats the model may repeat itself."""
        if not self.stop_repeats:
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
        if self.stop_repeats:
            nodes = self._settings_for(t, "setup", over).max_nodes
            if t.node_floor and nodes is not None and nodes <= t.node_floor:
                return (f"a solve of this design already failed on the mesh node limit at max_nodes {t.node_floor}: "
                        "raise max_nodes above that, or do not refine it")
            if self._repeats_launch(t, "setup", over, hint):
                return "an identical solve was already made"
        self._drop_question(t)
        if t.terminal:
            t.terminal, t.result = False, None
        t.refines += 1
        t.refining = t.remeshing = True         # the same faces, meshed again in setup; the solve follows
        if self.settings.model_checks_setup:
            over = self._finer_mesh(t.best_solve, over or {})
        else:
            t.refine_fidelity = self._settings_for(t, "setup", over).fidelity
        self._queue(t, "setup", hint=hint, priority=prio, overrides=over, reuse=t.best_solve)
        return None

    def _finer_mesh(self, best, over):
        """The settings of a re-solve's setup. Mesh numbers the model left out are those of the last mesh; when it
        gave none at all, code asks for about twice the nodes."""
        if any(over.get(k) is not None for k in MESH_NUMBERS):
            last = {k: best.mesh[k] for k in MESH_NUMBERS if best.mesh.get(k) is not None}
            return {**last, **over}
        (_, finest), (smallest, _) = MESH_RANGES["elements_across"], MESH_RANGES["size_floor_mm"]
        low, high = MESH_RANGES["node_budget"]
        budget = int(min(max(2 * best.mesh.get("n_nodes", low), low), high))
        self.log.event(f"{best.design_id}: the re-solve named no mesh numbers: code asks for up to {budget:,} nodes")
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
            if self.settings.model_checks_setup:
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
        self.log.event(parts(f"queued {new_id} for CAD creation ({what})",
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
        if self.plan_failures >= self.plan_failure_cap:
            return f"the planner failed {self.plan_failure_cap} times in a row: no more fresh variants"
        self.n_plans += 1
        call = {"id": self.n_plans, "kind": "plan", "st": None, "rec": None, "t0": time.time(), "dropped": False,
                "timeout": self.plan_timeout_s, "action": a, "priority": prio, "over": over,
                "history": self._history()}
        call["future"] = self.pool.submit(self._plan_worker, call)
        self.calls.append(call)
        self.log.event(parts("LLM: asked the planner for a new design", a.get("advice") or ""))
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
            self.log.both(f"no variant added: the planner gave no design ({err})")
            return
        self.plan_failures = 0
        if not self.costs.has_room():
            self.log.both("no variant added: the compute budget cannot afford another launch")
            return
        update = {"intent": item.intent, "prompt": item.prompt, "setup_prompt": item.setup_prompt,
                  "param_ranges": item.param_ranges}
        self.log.both(f"the planner's new design: {item.intent}")
        self._add_variant(call["action"], self.template, call["priority"], call["over"], None, None, update)

    def _discard(self, st, why):
        """cancel: a design that is running gets AuCaM's CANCEL (_cancel_discarded) and no further stage; one being
        decided or solved ends now. A solved design keeps its result on record, but it is not ranked, refined or used
        as a parent."""
        st.discarded = True
        self._drop_question(st)
        if st.inflight:
            st.cancelled = True
            self.to_cancel.add(st.job.design_id)
            return
        if st.terminal:
            st.disposition = "discarded"
            return
        self._settle(st)

    def _drop_question(self, st):
        if st.awaiting is not None:
            self._drop_call(st.awaiting)
            st.awaiting = None

    def _drop_questions(self):
        for c in self.calls:
            c["dropped"] = True
        self.calls, self.idle_call, self.start_call, self.round_call = [], None, None, None


# ---------------- which waiting launch starts next ----------------
MODEL_STAGES = ("design", "setup")
RECHECK_S = 15     # ask again this often while launches wait and nothing changed


def launch_key(req):
    return f"{req.context['design_id']}/{req.workflow_type}/{req.context.get('launch_no', 1)}"


def closest_result(controller, design_id):
    """How far this design, or else the one it fixes, was from the limits at its last good solve.
    worst_miss_pct 0: every limit met. None: nothing solved yet."""
    st = controller.designs.get(design_id)
    parent = controller.designs.get(st.parent) if st is not None and st.parent else None
    for owner in (st, parent):
        if owner is None or owner.best_solve is None:
            continue
        best = owner.best_solve
        report = scoring.check((best.result or {}).get("metrics") or {}, controller.limits, best.fidelity)
        misses = [100 * c["excess"] / (abs(c["limit"]) or 1.0) for c in report["limits"]
                  if c["value"] is not None and not c["ok"]]
        return {"of": owner.job.design_id, "fidelity": best.fidelity,
                "worst_miss_pct": round(max(misses, default=0.0), 1)}
    return None


def closest_first(keys, controller, waiting):
    """Launch keys ordered by how close their design is to the limits; unsolved ones last, in order."""
    def miss(k):
        near = closest_result(controller, waiting[k].context["design_id"])
        return near["worst_miss_pct"] if near else float("inf")
    return sorted(keys, key=miss)


class LLMStartPolicy(FIFOSchedulingPolicy):
    """The model says which waiting launches start. AuCaM runs refresh() in the background once per policy cycle, so the
    model call never blocks a poll, and select() starts what the model approved. Code steps in in three places only:
      - a launch of a design that was cancelled or whose campaign ended starts, so that its stage can end
      - a solve the model saw and did not list starts anyway: a finished design should not wait for a new one
      - when the model has answered, or could not, and nothing is approved or runs, the oldest waiting launch starts
    Every answer is logged to <workdir>/schedule.jsonl."""

    def __init__(self, controller):
        self.c = controller
        self.refresh_timeout_s = controller.decide_timeout_s + 15
        self.approved = set()              # launch keys the model (or a guard) approved
        self.asked = (None, 0.0)           # (what was asked about, when)
        self.settled = False               # a refresh ended since the last start by the stuck rule

    # ---- AuCaM asks which waiting launches start ----
    def select(self, candidates, ctx):
        waiting = {launch_key(r): r for r in candidates}
        self.approved |= {k for k, r in waiting.items() if self.c.cancel_reason(r.context["design_id"])}
        if self.settled and waiting and not self.approved.intersection(waiting) and not self._running(ctx):
            oldest = min(waiting, key=lambda k: waiting[k].context.get("requested_at", 0))
            self.approved.add(oldest)
            self.settled = False
        return [r for k, r in waiting.items() if k in self.approved]

    # ---- the model's answer, made in the background ----
    async def refresh(self, ctx, queued, obs):
        # queued also holds the model calls (calls.py): they are no stage launch and have no design
        launches = ((launch_key(r), r) for r in queued if r.workflow_type in STAGES)
        waiting = {k: r for k, r in launches if k not in self.approved}
        snap = None
        try:
            if waiting and self._worth_asking(waiting, ctx):
                self.settled = False       # the model is being asked: select() waits for the answer
                snap = self._snapshot(waiting, ctx)
                reply = await asyncio.to_thread(self._ask, snap)
                self._apply(C.ScheduleIn.model_validate(C._load_obj(reply.text)), waiting, ctx, snap)
        except Exception as e:             # an API error, a refusal, an unreadable answer, no budget
            self._record(snap, [], "", f"{type(e).__name__}: {e}"[:300])
        finally:
            self.settled = True            # also when AuCaM cancelled a refresh that took too long

    def _worth_asking(self, waiting, ctx):
        """Ask when something could start (a model place is free, or a solve waits) and the picture changed or
        RECHECK_S passed. Never without budget for the call."""
        if not self.c.costs.has_room():
            return False                   # the stuck rule in select() takes over
        if self._model_slots(ctx) <= 0 and not any(r.workflow_type == "solve" for r in waiting.values()):
            return False
        state = (frozenset(waiting), tuple(ctx.running_by_type.get(s, 0) for s in STAGES))
        if state == self.asked[0] and time.time() - self.asked[1] < RECHECK_S:
            return False
        self.asked = (state, time.time())
        return True

    def _ask(self, snap):
        """The model call, on a worker thread. It runs as an AuCaM workflow (calls.py)."""
        with calls.through(self.c.broker, abandoned=lambda: self.c.ended, row=(self.c.round_no, "controller", "", 0)):
            return llm.complete(
                "controller", [{"role": "system", "content": P.SCHEDULE_PROMPT},
                               {"role": "user", "content": C.snapshot_text("schedule", snap)}],
                profile=self.c.settings.profile, schema=C.ScheduleIn, timeout_s=self.c.decide_timeout_s)

    def _apply(self, answer, waiting, ctx, snap):
        """Approve what the model listed (design and setup only while a model place is free), then the solves it
        saw and left waiting."""
        free, start, over = self._model_slots(ctx), [], []
        for k in dict.fromkeys(answer.start):          # in the model's own order
            if k not in waiting:
                continue
            if waiting[k].workflow_type in MODEL_STAGES:
                if free <= 0:
                    over.append(k)                     # asked again when a place frees
                    continue
                free -= 1
            start.append(k)
        seen = {row["id"] for row in snap["waiting"]}
        left = closest_first([k for k, r in waiting.items() if r.workflow_type == "solve" and k in seen
                              and k not in start], self.c, waiting)
        why = (answer.why + (f" [held by the local model limit: {', '.join(over)}]" if over else "")
               + (f" [not left queued: {', '.join(left)}]" if left else ""))
        self.approved.update(start + left)
        self._record(snap, start + left, why, None)

    # ---- what the model is shown ----
    def _snapshot(self, waiting, ctx):
        rows = []
        for k, r in waiting.items():
            row = {"id": k, "stage": r.workflow_type,
                   "waiting_s": round(time.time() - r.context.get("requested_at", time.time())),
                   "closest_result": closest_result(self.c, r.context["design_id"])}
            if r.workflow_type == "solve":
                s, st = r.context["settings"], self.c.designs.get(r.context["design_id"])
                if not s.get("model_checks_setup"):
                    row["fidelity"] = s["fidelity"]
                row.update(solver_threads=s["solver_threads"], timeout_s=s["timeout_s"],
                           last_mesh_of_this_design=st.best_solve.mesh if st and st.best_solve else None)
            rows.append(row)
        running = [{"design_id": d, "stage": st.inflight} for d, st in self.c.designs.items()
                   if st.inflight and f"{d}/{st.inflight}/{st.launches[st.inflight]}" not in waiting]
        return {"decision_point": "schedule", "waiting": rows, "running": running,
                "cpu_cores": cpu_threads(self.c.table), "local_model_limit": local_model_limit(self.c.table),
                "launch_limits": self.c.table["limits"], "budget": self.c._budget()}

    def _running(self, ctx):
        return sum(ctx.running_by_type.get(s, 0) for s in STAGES)

    def _model_slots(self, ctx):
        """How many more design or setup launches the limit on the local model allows."""
        busy = sum(ctx.running_by_type.get(s, 0) for s in MODEL_STAGES)
        return max(0, local_model_limit(self.c.table) - busy)

    def _record(self, snap, start, why, error):
        with open(self.c.workdir / "schedule.jsonl", "a") as f:
            f.write(json.dumps({"ts": round(time.time(), 3), "start": start, "why": why, "error": error,
                                "snapshot": snap}, default=str) + "\n")
        what = "start " + ", ".join(start) if start else "wait"
        self.c.log.event(f"LLM: {what} ({why})" if error is None else f"no scheduling answer ({error}): {what}")
