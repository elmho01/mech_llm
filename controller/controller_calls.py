"""How the controller calls the cloud model: the guards, and the calls in flight.

ModelCalls is a mixin of LLMMode (llm_mode.py). It is the plumbing only; what an answer means is
decided by the controller's _resolve_* methods.

A call is a dict: id, kind (start, idle, stage, round or plan), st and rec (the design and its stage record, or None),
t0, snapshot (what the model is shown), text, schema, future, raw, rules_would, dropped.

  _can_call      the guards: max_decisions and the budget (books.py)
  _start_call    checks the guards and submits _worker to the pool
  _collect       on every poll: hands a finished or timed-out call to _resolve
"""
import time
import traceback

from campaign import calls
from controller import controller_llm as C
from controller import controller_prompts as P
from core import llm
from core import runlog
from controller.campaign_log import stage_word


class ModelCalls:
    def _can_call(self):
        """A reason the model may not be called now, or None."""
        if self.n_calls >= self.max_decisions:
            return f"max_decisions {self.max_decisions} reached"
        if not self.costs.has_room():
            return "the compute budget (cloud dollars included) is used up"
        return None

    def _worker(self, call):
        """Runs on a pool thread. AuCaM charges the call; it is on the round's controller row, not a design's."""
        design_id = call["st"].job.design_id if call["st"] is not None else None
        system = P.ROUND_CHECK if call["kind"] == "round" else self._system_prompt()
        with runlog.about(round=self.round_no, design_id=design_id, controller_call=call["id"]), \
                calls.through(self.broker, abandoned=lambda: call["dropped"],
                              row=(self.round_no, "controller", "", 0)):
            return llm.complete(
                "controller", [{"role": "system", "content": system}, {"role": "user", "content": call["text"]}],
                profile=self.settings.profile, schema=call["schema"], timeout_s=self.decide_timeout_s)

    def _start_call(self, kind, st, snapshot, schema, rec=None):
        """(call, None) with a model call started on the pool, or (None, why) when a guard stops it."""
        why = self._can_call()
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
        elif kind == "round":
            what = "whether to end the round"
        elif kind == "idle":
            what = "what to do with idle " + "/".join((snapshot.get("focus") or {}).get("idle") or ["resources"])
        else:
            what = f"{st.job.design_id}: {stage_word(rec.stage)} {rec.status}"
        self.log.quiet(f"LLM: asked the cloud model (call {call['id']}) about {what}")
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
                self._handle(call, reply, err)
            elif now - call["t0"] > call.get("timeout", self.decide_timeout_s):
                self._drop_call(call)              # a late answer is never read: nothing reads this future again
                self._handle(call, None, "timeout")

    def _handle(self, call, reply, err):
        """_resolve, but an unexpected error in it is logged, and the design it was about goes on without the model."""
        try:
            self._resolve(call, reply, err)
        except Exception as e:
            runlog.write("controller_reply_error", round=self.round_no, controller_call=call["id"], about=call["kind"],
                         error=traceback.format_exc())
            why = f"error while handling its reply, {type(e).__name__}: {e}"[:160]
            st = call["st"]
            if call["kind"] == "stage" and not (st.terminal or st.inflight or self.ended):
                self._fallback(st, call["rec"], why, None, None, why)
            else:
                self.fallbacks += 1
                self.log.both(f"no usable answer from the LLM ({why})")

    def _resolve(self, call, reply, err):
        {"start": self._resolve_start, "idle": self._resolve_idle, "stage": self._resolve_stage,
         "round": self._resolve_round, "plan": self._resolve_plan}[call["kind"]](call, reply, err)
