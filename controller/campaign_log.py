"""The logs of a campaign: what CampaignLog writes, and the plain-language lines it writes them in.

    log = CampaignLog(workdir, mode)
    log.event("queued D1 ...")       a short status line: events.txt, and the screen
    log.say("...")                   a detailed line: decisions.txt
    log.both("...")                  both
    log.action(st, rec, action)      a decision of the rules or the code on a design
    log.llm(...)                     a decision of the cloud model

Every decision is also a row of decisions.jsonl, and each call of the model has its full snapshot and reply in
controller/NNN_<kind>.json. live_view.py and run_flowchart.py parse the wording of the events.txt lines, so change
those phrases together with the regular expressions there.
"""
import json
import time



def _what_happened(row):
    """'design D1 solve (launch 2) succeeded' from a decision row's `after` block."""
    a = row.get("after")
    if not a:
        return None
    stage = {"design": "design", "setup": "face setup", "solve": "solve"}.get(a["stage"], a["stage"])
    word = {"success": "succeeded", "failed": f"failed ({a['reason']})", "cancelled": "was cancelled"}.get(
        a["status"], a["status"])
    return f"{row['design_id']}: {stage} (try {a['launch_no']}) {word}"


def _action_text(a):
    """One validated model action as a plain phrase."""
    kind, did = a.get("action"), a.get("design_id")
    over = a.get("settings") or {}
    extra = ""
    if over:
        extra = " with " + ", ".join(f"{k} {v}" for k, v in over.items())
    if kind == "end_round":
        return "end this round"
    if kind == "keep":
        return f"keep {did}'s result as it is"
    if kind == "cancel":
        return f"discard {did}"
    if kind == "rerun":
        where = {"design": "the design step", "setup": "the face setup"}.get(a.get("from_stage"), a.get("from_stage"))
        return f"redo {did} from {where}{extra}"
    if kind == "refine":
        return f"solve {did} again{extra}"
    if kind == "launch_variant":
        if a.get("mode") == "from_parent":
            return f"start a new design that fixes {a.get('parent_id')}{extra}"
        return f"start a fresh design from the same brief{extra}"
    return str(kind)


def narrate(row):
    """Plain-language lines for one decision row: what happened, who decided, what was decided and why."""
    lines = []
    act, decider = row.get("action") or {}, str(row.get("decider") or "")
    who = {"llm": "The LLM", "rules": "The rules", "code": "The code"}.get(decider, None)
    if row.get("controller") and row["controller"].get("kind") == "start":
        applied = row.get("applied") or []
        d = applied[0]["defaults"] if applied and "defaults" in applied[0] else {}
        if decider == "llm" and d:
            parts = [f"{stage} {k} {v}" for stage, s in d.items() for k, v in s.items()]
            lines.append("Start of campaign: the LLM picked its first-launch settings: " + "; ".join(parts) + ".")
        elif decider == "llm":
            lines.append("Start of campaign: the LLM kept the table's default settings.")
        else:
            lines.append(f"Start of campaign: the LLM could not be used ({decider.replace('fallback: ', '')}), "
                         "so the table's default settings are used.")
        return lines
    seen = _what_happened(row)
    if row.get("after") is None:
        seen = ("Asked whether to end the round" if (row.get("controller") or {}).get("kind") == "round" else
                "A resource went idle")
    if decider.startswith("fallback"):
        reason = decider[len("fallback: "):].replace(" -> rules", "")
        who_line = f"The LLM could not decide ({reason})"
        tail = "so the rules took over" if "-> rules" in decider else "so nothing was changed"
        lines.append(f"{seen}. {who_line}, {tail}: {act.get('why') or 'no change'}.")
    elif decider == "llm":
        applied, rejected = row.get("applied") or [], row.get("rejected") or []
        if applied:
            todo = "; ".join(_action_text(a) for a in applied)
            lines.append(f"{seen}. The LLM decided to {todo}.")
            for a in applied:
                if a.get("why"):
                    lines.append(f"    why: {a['why']}")
                if a.get("advice"):
                    lines.append(f"    advice passed on: {a['advice']}")
        else:
            by = "Code closed it" if act.get("kind") in ("stop", "done") else "The LLM decided"
            lines.append(f"{seen}. {by}: {act.get('why') or 'nothing to do'}.")
        if applied and _closed_by_code(row):
            lines.append(f"    code closed {row.get('design_id')}: {act.get('why')}")
        for r in rejected:
            what = _action_text(r["action"]) if isinstance(r.get("action"), dict) and "action" in r["action"] \
                else "an action"
            lines.append(f"    not allowed: {what} ({'; '.join(r.get('reasons') or r.get('note') or [])})")
        rw = row.get("rules_would")
        if rw and rw.get("kind") not in (None, "done") and applied:
            lines.append(f"    (the rules alone would have chosen: {rw['kind']} {rw.get('stage') or ''}".rstrip() + ")")
    else:
        kind, stage = act.get("kind"), act.get("stage")
        what = {"next": f"go on to {stage}", "rerun": f"try {stage} again", "stop": "stop working on this design",
                "done": "finish this design"}.get(kind, str(kind))
        by = (who or "The controller")
        lines.append(f"{seen}. {by} decided to {what}: {act.get('why') or ''}.")
    return lines


STAGE_WORDS = {"design": "CAD creation", "setup": "face selection", "solve": "simulation"}


def stage_word(stage):
    return STAGE_WORDS.get(stage, str(stage))


def _seen(row):
    """What just ended, with its reason: 'CAD creation failed (gate) - no valid solid', 'simulation succeeded'."""
    a = row.get("after")
    if not a:
        return ""
    w = stage_word(a["stage"])
    if a["status"] == "failed":
        err = [ln.strip() for ln in str((row.get("snapshot") or {}).get("error") or "").splitlines() if ln.strip()]
        return f"{w} failed ({a['reason']})" + (f" - {err[0][:120]}" if err else "")
    if a["status"] == "cancelled":
        return f"{w} was cancelled"
    return f"{w} succeeded"


def parts(head, *rest):
    """head, then each non-empty part after ': ' or '; '."""
    rest = [r for r in rest if r]
    return head + (": " + "; ".join(rest) if rest else "")


def _rule_line(did, act, seen, who=""):
    """One plain line for a next / rerun / stop / done action. who: a prefix such as 'LLM'."""
    kind, stage, why = act.get("kind"), act.get("stage"), act.get("why") or ""
    pre = f"{who}: " if who else ""
    if kind == "next":
        return parts(f"moved {did} to {stage_word(stage)}", seen)
    if kind == "rerun":
        return parts(f"sent {did} back to {stage_word(stage)}", seen, pre + why)
    if kind == "stop":
        return parts(f"stopped {did}", seen, pre + why)
    if kind == "done":
        return parts(f"finished {did}", pre + why)
    return parts(f"{did}: {kind}", seen, pre + why)


def simple_lines(row):
    """The shortest useful lines for one decision row: 'started D1 on CAD creation', 'moved D1 to simulation',
    'sent D1 back to CAD creation', 'stopped D1', 'finished D1', each with the reason. Works for every mode.
    A new variant's start line is written where the variant is created, and an idle decision that does
    nothing writes no line."""
    did, act = row.get("design_id"), row.get("action") or {}
    decider, seen = str(row.get("decider") or ""), _seen(row)
    if row.get("controller") and row["controller"].get("kind") == "start":
        return narrate(row)
    if "applied" not in row:                       # a rules or static row
        return [_rule_line(did, act, seen, "rules" if decider == "rules" else "")]
    applied = row.get("applied") or []
    if decider.startswith("fallback"):
        reason = decider[len("fallback: "):].replace(" -> rules", "")
        who = f"LLM unavailable ({reason}), rules" if "-> rules" in decider else f"LLM unavailable ({reason})"
        return [_rule_line(did, act, seen, who)] if did else []
    lines = []
    for x in applied:
        k, xid, why = x.get("action"), x.get("design_id") or did, x.get("why") or ""
        pre = "LLM: " + why if why else "LLM"
        over = x.get("settings") or {}
        extra = (" (" + ", ".join(f"{a} {b}" for a, b in over.items()) + ")") if over else ""
        if k == "keep":
            lines.append(parts(f"finished {xid}", pre))
        elif k == "rerun":
            lines.append(parts(f"sent {xid} back to {stage_word(x.get('from_stage'))}{extra}", seen, pre))
        elif k == "refine":
            lines.append(parts(f"re-running {xid} on simulation{extra}", pre))
        elif k == "cancel":
            lines.append(parts(f"dropped {xid}", pre))
        elif k == "end_round":
            lines.append(parts("ending the round", pre))
    if not applied and (row.get("controller") or {}).get("kind") == "round":
        why = (row.get("proposed") or {}).get("why")
        lines.append(parts("the round goes on", "LLM: " + why if why else "LLM"))
    if did and _closed_by_code(row):
        lines.append(_rule_line(did, act, seen, "code"))
    elif not applied and did and row.get("after"):
        lines.append(_rule_line(did, act, seen, "LLM"))
    return lines


def _closed_by_code(row):
    """True when the model was asked about a design and code ended it, the reply having nothing for it."""
    return (str(row.get("decider")) == "llm" and bool(row.get("after"))
            and (row.get("action") or {}).get("kind") in ("stop", "done"))


def check_lines(design_id, rec):
    """What the checks on a finished stage found, for decisions.txt (the full detail is in trace.jsonl)."""
    head = f"{design_id}: checks on {stage_word(rec.stage)} (try {rec.launch_no}):"
    if rec.status == "cancelled":
        return [f"{head} not finished, the launch was cancelled"]
    if rec.stage == "design":
        review = (rec.geometry or {}).get("cad_review")
        gate = "CAD gate passed" if rec.step_path else f"CAD gate failed ({rec.reason})"
        out = [f"{head} {gate}"]
        if rec.reason == "over_mass":
            out.append("    mass check: over the limit")
        elif rec.reason == "out_of_bounds":
            out.append("    envelope and keep-out check: the part does not fit")
        elif rec.status == "success":
            out.append("    mass check: not over the limit")
        if review is None:
            out.append("    picture review: not run")
        else:
            out.append(f"    picture review: verdict {review.get('verdict')}, kept {review.get('kept')}, "
                       f"{review.get('rebuilds')} rebuild(s), code check "
                       f"{'flagged' if review.get('code_flagged') else 'not flagged'}")
            out += [f"    {x}" for x in list(review.get("issues") or []) + list(review.get("notes") or [])]
        return out
    mesh = rec.mesh or {}
    mesh_line = [f"    mesh: {mesh.get('n_nodes')} nodes, worst element quality {mesh.get('sicn_min')}, "
                 f"{mesh.get('n_inverted')} inverted, volume error {mesh.get('volume_err')}"] if mesh else []
    if rec.stage == "setup":
        verdict = "face choice accepted" if rec.status == "success" else f"face choice failed ({rec.reason})"
        return [f"{head} {verdict}"] + mesh_line + [f"    {w}" for w in rec.warnings]
    out = [f"{head} {'passed' if rec.status == 'success' else f'failed ({rec.reason})'}"]
    return out + mesh_line + [f"    {w}" for w in rec.warnings]


# ---------------- the log files ----------------
def _primary_action(applied, action):
    """The one action a decision row reports: the given one, else the first the model had applied."""
    if action is not None:
        return {"kind": action.kind, "stage": action.stage, "hint": action.hint is not None, "why": action.why}
    if applied:
        a = applied[0]
        stage = a.get("from_stage") or {"refine": "solve", "launch_variant": "design"}.get(a.get("action"))
        return {"kind": a.get("action", "none"), "stage": stage, "hint": bool(a.get("advice")), "why": a.get("why", "")}
    return {"kind": "none", "stage": None, "hint": False, "why": ""}


def _stats(st, rec):
    return {"reruns": st.reruns, "launches": dict(st.launches), "local_tokens": st.local_tokens,
            "seconds": rec.seconds, "fidelity": rec.fidelity, "signals": rec.signals,
            "warnings": rec.warnings[:5], "spend": rec.spend.model_dump(), "error": (rec.error or "")[:300] or None}


def _after(rec):
    return {"stage": rec.stage, "status": rec.status, "reason": rec.reason, "launch_no": rec.launch_no}


class CampaignLog:
    def __init__(self, workdir, mode, echo=False):
        self.workdir, self.mode, self.echo = workdir, mode, echo
        self.t0 = time.time()
        self.decisions = []

    def _append(self, filename, text):
        with open(self.workdir / filename, "a") as f:
            f.write(text)

    def _stamp(self):
        return f"[{time.time() - self.t0:6.1f}s] "

    # ---- lines ----
    def event(self, lines):
        """Short status lines (started, moved, finished, each with its reason): events.txt, and the screen with echo."""
        stamp = self._stamp()
        text = "".join(stamp + line + "\n" for line in ([lines] if isinstance(lines, str) else lines))
        if text:
            self._append("events.txt", text)
            if self.echo:
                print(text, end="", flush=True)

    def say(self, lines):
        """Detailed lines: decisions.txt. A line that starts with four spaces goes under the one above."""
        stamp, text = self._stamp(), ""
        for line in ([lines] if isinstance(lines, str) else lines):
            text += (" " * len(stamp) + line.strip() if line.startswith("    ") else stamp + line) + "\n"
        self._append("decisions.txt", text)

    def both(self, text):
        self.say(text)
        self.event(text)

    # ---- decisions ----
    def record(self, row):
        """Keep a decision row, in memory and in decisions.jsonl, without a line for it."""
        row = {"ts": round(time.time(), 3), "mode": self.mode, **row}
        self.decisions.append(row)
        self._append("decisions.jsonl", json.dumps(row, default=str) + "\n")
        return row

    def _decision(self, row):
        row = self.record(row)
        self.say(narrate(row))
        self.event(simple_lines(row))

    def action(self, st, rec, action, decider=None):
        """What the rules or the code decided after a stage."""
        self._decision({"design_id": st.job.design_id, "after": _after(rec), "snapshot": _stats(st, rec),
                        "action": _primary_action((), action), **({"decider": decider} if decider else {})})

    def llm(self, st, rec, call, reply, err, decider, applied, rejected, action=None):
        """What the cloud model decided (st, rec and call can each be None)."""
        if call is not None:                      # what the model did, before the decision it led to
            if reply is not None:
                self.event(f"LLM: answered call {call['id']} in {reply.seconds:.1f}s "
                           f"({reply.input_tokens} tokens in, {reply.output_tokens} out, ${reply.usd:.4f})")
            else:
                self.event(f"LLM: call {call['id']} gave no usable answer ({err})")
        self._decision({
            "design_id": st.job.design_id if st is not None else None,
            "after": _after(rec) if rec is not None else None,
            "snapshot": _stats(st, rec) if rec is not None else None,
            "action": _primary_action(applied, action), "decider": decider,
            "proposed": call["raw"] if call is not None else None, "applied": applied, "rejected": rejected,
            "rules_would": call["rules_would"] if call is not None else None,
            "controller": self._call_usage(call, reply, err) if call is not None else None, "error": err})

    def _call_usage(self, call, reply, err):
        """What a model call cost, and the file that holds its full snapshot and reply."""
        folder = self.workdir / "controller"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{call['id']:03d}_{call['kind']}.json"
        path.write_text(json.dumps({
            "id": call["id"], "kind": call["kind"],
            "design_id": call["st"].job.design_id if call["st"] is not None else "-",
            "seconds": round(time.time() - call["t0"], 2), "snapshot": call["snapshot"],
            "reply": reply.text if reply is not None else None, "error": err}, indent=1, default=str))
        usage = {"call": call["id"], "kind": call["kind"], "file": str(path)}
        if reply is not None:
            usage.update(seconds=round(reply.seconds, 2), input_tokens=reply.input_tokens,
                         output_tokens=reply.output_tokens, usd=round(reply.usd, 6))
        return usage
