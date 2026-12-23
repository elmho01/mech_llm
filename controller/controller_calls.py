"""How the controller calls the cloud model: the guards, the calls in flight, and the log row of each answer.

ModelCalls is a mixin of StageController (campaign_controller.py). It is the plumbing only; what an answer means
is decided by the controller's _resolve_* methods.

A call is a dict: id, kind (start, idle, stage, user, round or plan), st and rec (the design and its stage record, or
None), t0, snapshot (what the model is shown), text, schema, future, raw, rules_would, dropped.

  _can_call      the guards: max_decisions and the budget (budget.py)
  _start_call    checks the guards, submits _worker to the pool, writes the "asked the cloud model" event
  _collect       on every poll, first thing in decide(): hands a finished or timed-out call to _resolve
  _log_llm       one decision row per answer (decisions.jsonl) and the "answered call" event; the full snapshot and
                 reply go to controller/NNN_<kind>.json (_save_call)

The controller supplies: pool, broker, calls, n_calls, cfg, costs, settings, rules (the mode's column), workdir,
mode, round_no, _event, _stats, _write_row and the methods _resolve_start, _resolve_idle, _resolve_stage,
_resolve_user, _resolve_round and _resolve_plan.
"""
import json
import time

from campaign import calls
from controller import controller_llm as C
from controller import controller_prompts as P
from core import llm
from core import runlog
from controller.campaign_log import stage_word


class ModelCalls:
    def _can_call(self, force=False):
        """A reason the model may not be called now, or None. The operator's messages are never refused (force)."""
        if force:
            return None
        if self.n_calls >= self.cfg["max_decisions"]:
            return f"max_decisions {self.cfg['max_decisions']} reached"
        if not self.costs.has_room():
            return "the compute budget (cloud dollars included) is used up"
        return None

    def _worker(self, call):
        """Runs on a pool thread. AuCaM charges the call; it is on the round's controller row, not a design's."""
        design_id = call["st"].job.design_id if call["st"] is not None else None
        system = (P.ROUND_CHECK if call["kind"] == "round" else
                  P.system_prompt(self.rules.free_prompt, "llm" in self.round_triggers,
                                  self.rules.cad_review == "llm", self.rules.refine_near_limit == "llm",
                                  self.rules.setup_prepares))
        with runlog.about(round=self.round_no, design_id=design_id, controller_call=call["id"]), \
                calls.through(self.broker, abandoned=lambda: call["dropped"],
                              row=(self.round_no, "controller", "", 0)):
            return llm.complete(
                "controller", [{"role": "system", "content": system}, {"role": "user", "content": call["text"]}],
                profile=self.settings.profile, schema=call["schema"], timeout_s=self.cfg["decide_timeout_s"])

    def _start_call(self, kind, st, snapshot, schema, rec=None, force=False):
        """(call, None) with a model call started on the pool, or (None, why) when a guard stops it."""
        why = self._can_call(force)
        if why:
            return None, why
        self.n_calls += 1
        call = {"id": self.n_calls, "kind": kind, "st": st, "rec": rec, "t0": time.time(), "snapshot": snapshot,
                "text": C.snapshot_text(snapshot["decision_point"], snapshot), "schema": schema,
                "rules_would": None, "raw": None, "dropped": False}
        call["future"] = self.pool.submit(self._worker, call)
        self.calls.append(call)
        if kind == "start":
            what = "the first-launch settings"
        elif kind == "user":
            what = "your message"
        elif kind == "round":
            what = "whether to end the round"
        elif kind == "idle":
            what = "what to do with idle " + "/".join((snapshot.get("focus") or {}).get("idle") or ["resources"])
        else:
            what = f"{st.job.design_id}: {stage_word(rec.stage)} {rec.status}"
        self._event(f"LLM: asked the cloud model (call {call['id']}) about {what}")
        return call, None

    def _drop_call(self, call, mark=True):
        """Stop waiting for a call: take it off the list and, with mark, flag it so nothing acts on its answer."""
        if mark:
            call["dropped"] = True
            runlog.write("controller_call_dropped", round=self.round_no, controller_call=call.get("id"),
                         about=call.get("kind"), why="its answer no longer applies or it ran out of time")
        self.calls = [c for c in self.calls if c is not call]

    def _collect(self):
        """Take the answers of finished calls, and give up on calls that are past the time limit."""
        now = time.time()
        for call in list(self.calls):
            if call["dropped"]:
                continue
            future = call["future"]
            if future.done():
                self._drop_call(call, mark=False)
                try:
                    reply, err = future.result(), None
                except Exception as e:             # an API error, a refusal, a time limit
                    reply, err = None, f"{type(e).__name__}: {e}"[:300]
                self._resolve(call, reply, err)
            elif now - call["t0"] > call.get("timeout", self.cfg["decide_timeout_s"]):
                self._drop_call(call)              # a late answer is never read: nothing reads this future again
                self._resolve(call, None, "timeout")

    def _resolve(self, call, reply, err):
        {"start": self._resolve_start, "idle": self._resolve_idle, "stage": self._resolve_stage,
         "user": self._resolve_user, "round": self._resolve_round,
         "plan": self._resolve_plan}[call["kind"]](call, reply, err)

    def _save_call(self, call, reply, err):
        """The full snapshot and reply of a call, next to the decision log. Returns the path."""
        d = self.workdir / "controller"
        d.mkdir(parents=True, exist_ok=True)
        did = call["st"].job.design_id if call["st"] is not None else "-"
        path = d / f"{call['id']:03d}_{call['kind']}.json"
        path.write_text(json.dumps({
            "id": call["id"], "kind": call["kind"], "design_id": did, "seconds": round(time.time() - call["t0"], 2),
            "snapshot": call["snapshot"], "reply": reply.text if reply is not None else None, "error": err}, indent=1,
            default=str))
        return str(path)

    @staticmethod
    def _primary_action(applied, action):
        """The one action a decision row reports: the given one, else the first the model had applied."""
        if action is not None:
            return {"kind": action.kind, "stage": action.stage, "hint": action.hint is not None, "why": action.why}
        if applied:
            a = applied[0]
            stage = a.get("from_stage") or {"refine": "solve", "launch_variant": "design"}.get(a.get("action"))
            return {"kind": a.get("action", "none"), "stage": stage, "hint": bool(a.get("advice")),
                    "why": a.get("why", "")}
        return {"kind": "none", "stage": None, "hint": False, "why": ""}

    def _call_usage(self, call, reply, err):
        """What a model call cost, with the file that holds its full snapshot and reply."""
        usage = {"call": call["id"], "kind": call["kind"], "file": self._save_call(call, reply, err)}
        if reply is not None:
            usage.update(seconds=round(reply.seconds, 2), input_tokens=reply.input_tokens,
                         output_tokens=reply.output_tokens, usd=round(reply.usd, 6))
        return usage

    def _log_llm(self, st, rec, call, reply, err, decider, applied, rejected, action=None):
        """Write a decision row for a model-driven decision (st, rec and call can each be None)."""
        row = {"ts": round(time.time(), 3), "mode": self.mode,
               "design_id": st.job.design_id if st is not None else None,
               "after": ({"stage": rec.stage, "status": rec.status, "reason": rec.reason, "launch_no": rec.launch_no}
                         if rec is not None else None),
               "snapshot": self._stats(st, rec) if rec is not None else None,
               "action": self._primary_action(applied, action), "decider": decider,
               "proposed": call["raw"] if call is not None else None,
               "applied": applied, "rejected": rejected,
               "rules_would": call["rules_would"] if call is not None else None,
               "controller": self._call_usage(call, reply, err) if call is not None else None, "error": err}
        if call is not None:                      # what the cloud model did, before the decision it led to
            if reply is not None:
                self._event(f"LLM: answered call {call['id']} in {reply.seconds:.1f}s "
                            f"({reply.input_tokens} tokens in, {reply.output_tokens} out, ${reply.usd:.4f})")
            else:
                self._event(f"LLM: call {call['id']} gave no usable answer ({err})")
        self._write_row(row)
