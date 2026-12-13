"""Look at a freshly built design before it goes on to setup and simulation, and rebuild it when it looks wrong.

    rec, summary = review_design(job, rec, folder, profile=..., attempts=2)

rec is the design record run_design returned (status "success"). The part is drawn from four sides, a cloud model
looks at the pictures next to the brief (cad_check.py), and a plain bounding-box check measures it against the
envelope. When the model says "fix" or the box check flags the part, the Builder is asked again with its previous
script and the findings, and the new design is looked at in the same way, at most `rounds` times. The design with
the fewest major findings is kept (the earliest one on a tie).

`rounds` is the run setting cad_review_rounds (0: off, the record comes back unchanged). In the static, rules and
mixed modes it is the value table's number (settings.cad_review_rounds), a fixed rule for every design; in llm mode
the controller sets it per launch, and the table's number is its starting value (settings/modes.md, rule cad_review). The review is advice: any error in it (pictures, model call,
a failed rebuild) keeps the design as it was and is written down, and nothing here raises.

Files, next to the design's folder (<folder> is the tryN folder):
    <folder>/cad_review/lookK/      pictures and review.json of the Kth look (look0 is the design as built)
    <folder>/rebuildK/<id>/         the Builder's files for the Kth rebuild
    <folder>/cad_review.json        every look, what was kept, and `steps`: each look and rebuild in order with
                                    its start and end time (live_view.py draws one tile per step; the file is
                                    rewritten after every step, with running true until the review is over)
    <folder>/<id>/record_pre_review.json   the original record, when a rebuilt design replaces it; the replacement
                                    is written to <folder>/<id>/record.json, where the later stages read it

Model calls are booked to the design's own ledger tags (design_id), role cad_check.
"""
import json
import pathlib
import time
from types import SimpleNamespace

import stopper

def badness(item):
    """Major findings, plus one when the box check flags the part. None when the look failed (no verdict)."""
    if "review" not in item or "code" not in item:
        return None
    return sum(i["severity"] == "major" for i in item["review"]["issues"]) + int(item["code"]["flagged"])


def look_summary(k, item):
    if "error" in item:
        return {"look": k, "error": item["error"][:200]}
    r, c = item["review"], item["code"]
    return {"look": k, "verdict": r["verdict"], "code_flagged": c["flagged"], "overshoot_mm": c["overshoot_mm"],
            "issues": [f"{i['severity']} {i['kind']}: {i['where']}"[:140] for i in r["issues"]][:5]}


def review_design(job, rec, folder, rounds=0, profile=None, model=None, attempts=2, temperature=0.4,
                  seed=None, cancel=None):
    """(design record to carry on with, short summary dict or None when the review is off)."""
    if rounds <= 0 or rec.get("status") != "success":
        return rec, None
    folder = pathlib.Path(folder)
    looks, designs = [], [rec]     # looks[k] is the item for designs[k]
    notes, steps = [], []

    def progress(now):
        """Write what is done so far and what is under way, for live_view."""
        try:
            (folder / "cad_review.json").write_text(json.dumps(
                {"running": True, "now": now, "now_at": time.time(), "steps": steps}, indent=2))
        except OSError:
            pass

    try:
        import cad_check
        from repair_loop import run_design
        args = SimpleNamespace(views=cad_check.VIEWS, dry_run=False, model=model)
        for k in range(rounds + 1):
            script = pathlib.Path(designs[k]["script_path"])
            progress(f"CAD review {k + 1}")
            t0 = time.time()
            item = cad_check.check(f"look{k}", script.with_suffix(".step"), job, folder / "cad_review", args,
                                   script=script, tag=job.design_id, quiet=True)
            looks.append(item)
            steps.append({"kind": "look", "t0": t0, "t1": time.time(), **look_summary(k, item),
                          "summary": ((item.get("review") or {}).get("summary") or "")[:400],
                          "image": str(folder / "cad_review" / f"look{k}" / "iso.png")})
            if "error" in item or not cad_check.needs_fix(item) or k == rounds:
                break
            if cancel is not None and cancel():
                notes.append("stopped by cancel")
                break
            progress(f"Redesign {k + 1}")
            t0 = time.time()
            new = run_design(job.builder_prompt(), max_attempts=attempts, workdir=str(folder / f"rebuild{k + 1}"),
                             temperature=temperature, parent_context=cad_check.rebuild_context(script, item),
                             seed=job.seed if seed is None else seed, design_id=job.design_id, profile=profile)
            steps.append({"kind": "rebuild", "k": k + 1, "t0": t0, "t1": time.time(), "status": new["status"]})
            if new["status"] != "success":
                notes.append(f"rebuild {k + 1} failed at the CAD gate")
                break
            new["attempts"] = designs[k].get("attempts", []) + new.get("attempts", [])
            designs.append(new)
    except stopper.Stopped:                # the campaign ended: the designs made so far stand
        notes.append("stopped: the campaign had ended")
    except Exception as e:                 # the review is advice: never lose the design
        notes.append("review stopped: " + repr(e)[:300])

    scored = [(badness(it), i) for i, it in enumerate(looks) if badness(it) is not None]
    keep = min(scored)[1] if scored else 0     # a look that failed has no score: the best judged design is kept
    chosen = designs[keep]
    if keep > 0:
        d = folder / job.design_id
        orig = d / "record.json"
        if orig.exists() and not (d / "record_pre_review.json").exists():
            (d / "record_pre_review.json").write_text(orig.read_text())
        orig.write_text(json.dumps(chosen, indent=2))
    summary = {"rebuilds": len(designs) - 1, "kept": "original" if keep == 0 else f"rebuild{keep}",
               "final": look_summary(keep, looks[keep]) if looks else None,
               "looks": [look_summary(k, it) for k, it in enumerate(looks)], "notes": notes,
               "steps": steps, "running": False}
    try:
        (folder / "cad_review.json").write_text(json.dumps(summary, indent=2))
    except OSError:
        pass
    brief = {"rebuilds": summary["rebuilds"], "kept": summary["kept"], "notes": notes,
             "verdict": (summary["final"] or {}).get("verdict"), "code_flagged": (summary["final"] or {}).get("code_flagged"),
             "issues": (summary["final"] or {}).get("issues", [])[:3]}
    return chosen, brief
