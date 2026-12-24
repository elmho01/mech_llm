"""The Builder agent. A local model writes a CadQuery script, the CAD check (stages/design.py) builds it, and a failure
goes back to the model until the script passes or max_attempts is used up.

    record = run_design(brief, workdir=folder, design_id="d1")
"""
import datetime
import hashlib
import json
import pathlib
import re
import time

from core import llm
from core import loading
from core import runlog
from stages.design import build

SYSTEM = loading.prompt("builder", "system")
FIX_SCRIPT = loading.prompt("builder", "fix_script_error")
FIX_GEOMETRY = loading.prompt("builder", "fix_geometry_checks")


def sha(path):
    p = pathlib.Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else None


def error_class(res):
    """Short label so failures can be counted by type."""
    if res["ok"]:
        return None
    if res["stage"] == "gate":
        return "gate: " + res["problems"][0][:40]
    last = res["error"].strip().splitlines()[-1]
    return "timeout" if last.startswith("timeout") else last.split(":")[0]


def extract_code(text):
    """The first code block of a model reply, or the whole reply when it has none."""
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def make_feedback(res):
    """What the model is told when its script failed: the error or the failed checks."""
    if res["stage"] == "script":
        return loading.fill(FIX_SCRIPT, error=res["error"])
    return loading.fill(FIX_GEOMETRY, problems="; ".join(res["problems"]))


def _messages(brief, parent_context, last_text, feedback):
    """The chat so far: the brief (with the parent design's context, if any) and, after a failure, the last
    reply and the feedback on it."""
    user = brief if parent_context is None else brief + "\n\n" + parent_context
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    if last_text is not None:
        messages += [{"role": "assistant", "content": last_text}, {"role": "user", "content": feedback}]
    return messages


def _attempt_row(design_id, k, had_parent, reply, res, cad_s, script, step, temperature, seed):
    """One line of attempts.jsonl: what the model did and what the CAD gate said."""
    return {"ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "design_id": design_id, "attempt": k, "had_parent": had_parent,
            "model": reply.model, "backend": reply.backend, "temperature": temperature,
            "ok": res["ok"], "stage": res["stage"], "error_class": error_class(res),
            "error": res.get("error") or "; ".join(res.get("problems") or []) or None,
            "finish_reason": reply.finish_reason,
            "prompt_tokens": reply.input_tokens, "completion_tokens": reply.output_tokens,
            "llm_s": round(reply.seconds, 2), "cad_s": round(cad_s, 2),
            "script_sha": sha(script),
            "volume_mm3": res.get("volume_mm3"), "bbox_mm": res.get("bbox_mm"),
            "seed": None if seed is None else seed + k}


def run_design(brief, *, workdir, design_id, max_attempts=2, temperature=0.4, parent_context=None, seed=None,
               profile=None, timeout_s=None, think=True):
    """Make one valid design: a record with status "success" (script_path, result) or "failed", and its attempts.

    Files go to <workdir>/<design_id>/: attemptK.py, attemptK.step and record.json.
    parent_context: text added to the brief (an earlier script and what to change). timeout_s: time limit of each model
    call; None keeps the one in llm_config.json. think False: a local model answers without reasoning first."""
    d = pathlib.Path(workdir) / design_id
    d.mkdir(parents=True, exist_ok=True)
    attempts, last_text, feedback = [], None, None

    for k in range(1, max_attempts + 1):
        reply = llm.complete("builder", _messages(brief, parent_context, last_text, feedback), profile=profile,
                             temperature=temperature, seed=None if seed is None else seed + k,
                             timeout_s=timeout_s, think=think)
        think = think and reply.finish_reason != "length"        # it ran out of room: answer directly next time
        last_text = reply.text
        script, step = d / f"attempt{k}.py", d / f"attempt{k}.step"
        script.write_text(extract_code(last_text))

        t0 = time.time()
        res = build(str(script), str(step))
        cad_s = time.time() - t0

        row = _attempt_row(design_id, k, parent_context is not None, reply, res, cad_s, script, step,
                           temperature, seed)
        attempts.append(row)
        with open(pathlib.Path(workdir) / "attempts.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        runlog.write("cad_gate", script=str(script), ok=res["ok"], failed_at=None if res["ok"] else res["stage"],
                     error=row["error"], volume_mm3=row["volume_mm3"], bbox_mm=row["bbox_mm"])

        if res["ok"]:
            record = {"design_id": design_id, "status": "success", "result": res,
                      "script_path": str(script), "attempts": attempts}
            break
        feedback = make_feedback(res)
    else:
        record = {"design_id": design_id, "status": "failed", "attempts": attempts}
    (d / "record.json").write_text(json.dumps(record, indent=2))
    return record
