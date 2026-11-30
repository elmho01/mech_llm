import json, pathlib
from repair_loop import run_design

def sort_key(rec):
    """Valid designs only: fewer repair attempts first, then fewer completion tokens."""
    a = rec["attempts"]
    return (len(a), sum(x["completion_tokens"] for x in a))

def parent_context(script_text):
    return ("Here is a previous valid design:\n```python\n" + script_text + "\n```\n"
            "Produce a different variation of this design that still satisfies the brief. "
            "Return the complete script in one python code block.")

def run_rounds(brief, n_per_round=5, n_rounds=3, max_attempts=2, use_parent=True):
    parent_script, history = None, []
    for rnd in range(1, n_rounds + 1):
        ctx = parent_context(parent_script) if (use_parent and parent_script) else None
        round_best, valid = None, 0
        for _ in range(n_per_round):
            rec = run_design(brief, max_attempts=max_attempts, parent_context=ctx)
            ok = rec["status"] == "success"
            history.append({"round": rnd, "design_id": rec["design_id"], "valid": ok,
                            "attempts": len(rec["attempts"]),
                            "completion_tokens": sum(a["completion_tokens"] for a in rec["attempts"]),
                            "volume_mm3": rec["result"]["volume_mm3"] if ok else None,
                            "bbox_mm": rec["result"]["bbox_mm"] if ok else None})
            if ok:
                valid += 1
                if round_best is None or sort_key(rec) < sort_key(round_best):
                    round_best = rec
        if round_best:
            parent_script = pathlib.Path(round_best["script_path"]).read_text()
        print(f"round {rnd}: valid {valid}/{n_per_round}"
              + (f", parent for next: {round_best['design_id']}" if round_best else ", no valid design"))
    pathlib.Path("runs").mkdir(exist_ok=True)
    tag = "parent" if use_parent else "control"
    pathlib.Path(f"runs/rounds_{tag}.json").write_text(json.dumps(history, indent=2))
    return history