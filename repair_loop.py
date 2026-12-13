"""The Builder repair loop: the model writes a CadQuery script, the CAD gate checks it, and a failure goes back to
the model as feedback until the script passes or max_attempts is used up."""
import datetime
import hashlib
import json
import pathlib
import re
import time
import uuid

import ledger
import llm
import run_paths
from builder_llm import SYSTEM
from cad_tool import build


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
        issue = f"The script failed to run with this error:\n{res['error']}"
    else:
        issue = "The script ran but the geometry failed checks: " + "; ".join(res["problems"])
    return (issue + "\n\nFix the script. Return the complete corrected script "
            "in a single python code block, following the original rules.")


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
            "error": res.get("error") or res.get("problems"),
            "finish_reason": reply.finish_reason,
            "prompt_tokens": reply.input_tokens, "completion_tokens": reply.output_tokens,
            "llm_s": round(reply.seconds, 2), "cad_s": round(cad_s, 2),
            "script_sha": sha(script), "step_sha": sha(step),
            "volume_mm3": res.get("volume_mm3"), "bbox_mm": res.get("bbox_mm"),
            "seed": None if seed is None else seed + k}


def run_design(brief, max_attempts=2, workdir=None, temperature=0.4, parent_context=None, seed=None,
               design_id=None, profile=None):
    """Make one valid design: a record with status "success" (script_path, result) or "failed", and its attempts.

    Files go to <workdir>/<design_id>/: attemptK.py, attemptK.step and record.json.
    workdir: default a new timestamped folder, runs/designs/<MMDD_HHMMSS> (run_paths.new_dir)."""
    workdir = workdir or run_paths.new_dir("designs")
    design_id = design_id or uuid.uuid4().hex[:8]
    d = pathlib.Path(workdir) / design_id
    d.mkdir(parents=True, exist_ok=True)
    attempts, last_text, feedback = [], None, None

    for k in range(1, max_attempts + 1):
        with ledger.tags(design_id=design_id):
            reply = llm.complete("builder", _messages(brief, parent_context, last_text, feedback), profile=profile,
                                 temperature=temperature, seed=None if seed is None else seed + k)
        last_text = reply.text
        script, step = d / f"attempt{k}.py", d / f"attempt{k}.step"
        script.write_text(extract_code(last_text))

        t0 = time.time()
        res = build(str(script), str(step))
        cad_s = time.time() - t0
        with ledger.tags(design_id=design_id):
            ledger.record_tool("cad", cad_s, ok=res["ok"])

        row = _attempt_row(design_id, k, parent_context is not None, reply, res, cad_s, script, step,
                           temperature, seed)
        attempts.append(row)
        with open(pathlib.Path(workdir) / "attempts.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

        if res["ok"]:
            record = {"design_id": design_id, "status": "success", "result": res,
                      "script_path": str(script), "attempts": attempts}
            break
        feedback = make_feedback(res)
    else:
        record = {"design_id": design_id, "status": "failed", "attempts": attempts}
    (d / "record.json").write_text(json.dumps(record, indent=2))
    return record
