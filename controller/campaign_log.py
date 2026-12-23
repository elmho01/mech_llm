"""Plain-language lines for a campaign's logs, built from the rows the controller writes to decisions.jsonl.

  narrate(row)       the detailed lines for decisions.txt: what happened, who decided, what, and why
  simple_lines(row)  the short status lines for events.txt: 'moved D1 to simulation', 'finished D1', ...

Pure functions: they read a row and return text, nothing else. live_view.py and run_flowchart.py parse the
wording of the events.txt lines, so change those phrases together with the regular expressions there.
"""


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
    if kind == "stop":
        return "stop the campaign"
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
    """Plain-language lines for one decision row: what happened, who decided, what was decided and why.
    Works for every mode, from the rows written by _log and _log_llm."""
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
        seen = {"user": "You sent a message", "round": "Asked whether to end the round"}.get(
            (row.get("controller") or {}).get("kind"), "A resource went idle")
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
        elif k == "stop":
            lines.append(parts("stopping the campaign", pre))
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
            and (row.get("action") or {}).get("kind") in ("stop", "done")
            and not any(a.get("action") == "stop" for a in row.get("applied") or []))     # the model's own stop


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
