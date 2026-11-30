# repair_loop.py
import json, pathlib, re, time, uuid
from builder_llm import client, MODEL, SYSTEM
from cad_tool import build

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

def run_design(brief, max_attempts=2, workdir="runs", temperature=0.4, parent_context=None):
    design_id = uuid.uuid4().hex[:8]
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

        t0 = time.time()
        r = client.chat.completions.create(model=MODEL, temperature=temperature, messages=messages)
        llm_s = time.time() - t0
        last_text = r.choices[0].message.content
        script = d / f"attempt{k}.py"
        script.write_text(extract_code(last_text))

        t1 = time.time()
        res = build(str(script), str(d / f"attempt{k}.step"))
        cad_s = time.time() - t1

        attempts.append({"attempt": k, "ok": res["ok"], "stage": res["stage"],
                         "error": res.get("error") or res.get("problems"),
                         "prompt_tokens": r.usage.prompt_tokens,
                         "completion_tokens": r.usage.completion_tokens,
                         "llm_s": round(llm_s, 2), "cad_s": round(cad_s, 2)})
        if res["ok"]:
            record = {"design_id": design_id, "status": "success", "result": res,
                      "script_path": str(script), "attempts": attempts}
            break
        feedback = make_feedback(res)
    else:
        record = {"design_id": design_id, "status": "failed", "attempts": attempts}
    (d / "record.json").write_text(json.dumps(record, indent=2))
    return record
