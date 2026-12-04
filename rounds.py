import json, pathlib
from repair_loop import run_design
SEED0 = 12345
def sort_key(rec):
    """Valid designs only: fewer repair attempts first, then fewer completion tokens."""
    a = rec["attempts"]
    return (len(a), sum(x["completion_tokens"] for x in a))

def parent_context(script_text):
    return ("Here is a previous valid design:\n```python\n" + script_text + "\n```\n"
            "Produce a different variation of this design that still satisfies the brief. "
            "Return the complete script in one python code block.")

def run_rounds(brief, label="run", n_per_round=5, n_rounds=3, max_attempts=2, use_parent=True):
    parent_script, history = None, []
    tag = "parent" if use_parent else "control"
    for rnd in range(1, n_rounds + 1):
        ctx = parent_context(parent_script) if (use_parent and parent_script) else None
        round_best, valid = None, 0
        for i in range(n_per_round):
            try:
                rec = run_design(brief, max_attempts=max_attempts, parent_context=ctx, seed=SEED0 + 1000 * rnd + i)
            except Exception as e:
                history.append({"round": rnd, "valid": False, "error": repr(e)})
                continue
            ok = rec["status"] == "success"
            history.append({"round": rnd, "design_id": rec["design_id"], "valid": ok,
                            "attempts": len(rec["attempts"]),
                            "completion_tokens": sum(a["completion_tokens"] for a in rec["attempts"]),
                            "volume_mm3": rec["result"]["volume_mm3"] if ok else None,
                            "bbox_mm": rec["result"]["bbox_mm"] if ok else None})
            with open(f"runs/rounds_{label}_{tag}.jsonl", "a") as f:
                f.write(json.dumps(history[-1]) + "\n")
            if ok:
                valid += 1
                if round_best is None or sort_key(rec) < sort_key(round_best):
                    round_best = rec
        if round_best:
            parent_script = pathlib.Path(round_best["script_path"]).read_text()
        print(f"round {rnd}: valid {valid}/{n_per_round}"
              + (f", parent for next: {round_best['design_id']}" if round_best else ", no valid design"))
    pathlib.Path("runs").mkdir(exist_ok=True)
    pathlib.Path(f"runs/rounds_{label}_{tag}.json").write_text(json.dumps(history, indent=2))
    return history