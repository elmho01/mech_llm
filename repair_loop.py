# repair_loop.py
import json, pathlib, re, time, uuid
import ledger, llm
from builder_llm import SYSTEM
from cad_tool import build
import hashlib, datetime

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
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return m.group(1) if m else text

def make_feedback(res):
    if res["stage"] == "script":
        issue = f"The script failed to run with this error:\n{res['error']}"
    else:
        issue = "The script ran but the geometry failed checks: " + "; ".join(res["problems"])
    return (issue + "\n\nFix the script. Return the complete corrected script "
            "in a single python code block, following the original rules.")

def run_design(brief, max_attempts=2, workdir="runs", temperature=0.4, parent_context=None, seed=None,
               design_id=None, profile=None):
    design_id = design_id or uuid.uuid4().hex[:8]
    d = pathlib.Path(workdir) / design_id
    d.mkdir(parents=True, exist_ok=True)
    attempts, last_text, feedback = [], None, None

    for k in range(1, max_attempts + 1):
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": brief if parent_context is None
                                                else brief + "\n\n" + parent_context}]
        if last_text is not None:
            messages += [{"role": "assistant", "content": last_text},
                         {"role": "user", "content": feedback}]

        with ledger.tags(design_id=design_id):
            r = llm.complete("builder", messages, profile=profile, temperature=temperature,
                             seed=None if seed is None else seed + k)
        last_text = r.text
        script = d / f"attempt{k}.py"
        script.write_text(extract_code(last_text))

        step = d / f"attempt{k}.step"
        script.write_text(extract_code(last_text))
        
        t1 = time.time()
        res = build(str(script), str(step))
        cad_s = time.time() - t1
        with ledger.tags(design_id=design_id):
            ledger.record_tool("cad", cad_s, ok=res["ok"])

        row = {"ts": datetime.datetime.now().isoformat(timespec="seconds"),
               "design_id": design_id, "attempt": k, "had_parent": parent_context is not None,
               "model": r.model, "backend": r.backend, "temperature": temperature,
               "ok": res["ok"], "stage": res["stage"], "error_class": error_class(res),
               "error": res.get("error") or res.get("problems"),
               "finish_reason": r.finish_reason,
               "prompt_tokens": r.input_tokens,
               "completion_tokens": r.output_tokens,
               "llm_s": round(r.seconds, 2), "cad_s": round(cad_s, 2),
               "script_sha": sha(script), "step_sha": sha(step),
               "volume_mm3": res.get("volume_mm3"), "bbox_mm": res.get("bbox_mm"),
               "seed": None if seed is None else seed + k}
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
