"""Look at a freshly built design before it goes on to setup and simulation, and rebuild it when it looks wrong.

    rec, summary = review_design(job, rec, folder, profile=..., attempts=2)

rec is the design record run_design returned (status "success"). The part is drawn from four sides, a cloud model
looks at the pictures next to the brief (cad_check.py), and code measures it against the envelope and the keep-out
boxes. When the model says "fix" or the code check flags the part, the Builder is asked again with its previous
script and the findings, and the new design is looked at in the same way, at most `rounds` times. A design that
passes the code check is always kept over one that does not; among equals, the one with the fewest major findings
(the earliest on a tie). A kept design that still fails the code check is failed by the design stage (launch.py).

context: the text the design was launched with (a fix of another design, a retry, a controller note). The reviewer
and every rebuild are told it too, without the script in it, so neither undoes what the launch asked for.
over_limit: says when a rebuilt design is over the mass limit. Such a rebuild is never looked at or kept; it uses up
one of the `rounds`, and the next one is told the weight.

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

Model calls belong to the design stage that asked for them (role cad_check).
"""
import json
import pathlib
import re
import time
from types import SimpleNamespace

from core import prompt_files
from core import stopper
from core import runlog

def badness(item):
    """(1 when the code check flags the part, major findings): smaller is better, so a part that fits always beats
    one that does not. None when the look failed (no verdict)."""
    if "review" not in item or "code" not in item:
        return None
    return int(item["code"]["flagged"]), sum(i["severity"] == "major" for i in item["review"]["issues"])


def look_summary(k, item):
    if "error" in item:
        return {"look": k, "error": item["error"][:200]}
    r, c = item["review"], item["code"]
    return {"look": k, "verdict": r["verdict"], "code_flagged": c["flagged"], "overshoot_mm": c["overshoot_mm"],
            "issues": [f"{i['severity']} {i['kind']}: {i['where']}"[:140] for i in r["issues"]][:5]}


def rebuild_prompt(review_text, context=None, rejected=None):
    """What a rebuild is told: the launch's own instructions, the review's findings, and why the last rebuild was
    rejected."""
    parts = []
    if context:
        instructions = re.sub(r"```.*?```\n?", "", context, flags=re.S).strip()    # one script only: the current one
        parts.append(prompt_files.fill(prompt_files.get("builder", "rebuild_earlier_instructions"),
                                       instructions=instructions))
    parts.append(review_text)
    if rejected:
        parts.append(prompt_files.fill(prompt_files.get("builder", "rebuild_over_mass"), why=rejected))
    return "\n\n".join(parts)


def review_design(job, rec, folder, rounds=0, profile=None, model=None, attempts=2, temperature=0.4,
                  seed=None, cancel=None, context=None, over_limit=None, timeout_s=None):
    """(design record to carry on with, short summary dict or None when the review is off)."""
    if rounds <= 0 or rec.get("status") != "success":
        return rec, None
    folder = pathlib.Path(folder)
    looks, designs = [], [rec]     # looks[i] is the item for designs[i]
    numbers = [0]                  # numbers[i]: the rebuild that made designs[i] (0: the design as built)
    notes, steps = [], []

    def progress(now):
        """Write what is done so far and what is under way, for live_view."""
        try:
            (folder / "cad_review.json").write_text(json.dumps(
                {"running": True, "now": now, "now_at": time.time(), "steps": steps}, indent=2))
        except OSError:
            pass

    try:
        from agents import cad_check
        from agents.repair_loop import run_design
        args = SimpleNamespace(views=cad_check.VIEWS, dry_run=False, model=model)

        def look(i):
            """Look at designs[i], and record what was seen."""
            n = numbers[i]
            script = pathlib.Path(designs[i]["script_path"])
            progress(f"CAD review {n + 1}")
            t0 = time.time()
            item = cad_check.check(f"look{n}", script.with_suffix(".step"), job, folder / "cad_review", args,
                                   script=script, quiet=True, context=context)
            looks.append(item)
            runlog.write("cad_look", look=n, needs_fix=None if "error" in item else cad_check.needs_fix(item),
                         result=item)
            steps.append({"kind": "look", "t0": t0, "t1": time.time(), **look_summary(n, item),
                          "summary": ((item.get("review") or {}).get("summary") or "")[:400],
                          "image": str(folder / "cad_review" / f"look{n}" / "iso.png")})
            return item

        item = look(0)
        n, rejected, too_heavy_why = 0, 0, None
        base_seed = job.seed if seed is None else seed
        while "error" not in item and cad_check.needs_fix(item) and n < rounds:
            if cancel is not None and cancel():
                notes.append("stopped by cancel")
                break
            n += 1
            progress(f"Redesign {n}")
            t0 = time.time()
            script = pathlib.Path(designs[-1]["script_path"])
            new = run_design(job.builder_prompt(), max_attempts=attempts, workdir=str(folder / f"rebuild{n}"),
                             temperature=temperature,
                             parent_context=rebuild_prompt(cad_check.rebuild_context(script, item), context,
                                                           too_heavy_why),
                             # another seed after a rejection, so the same answer does not come back
                             seed=None if base_seed is None else base_seed + 101 * rejected,
                             design_id=job.design_id, profile=profile, timeout_s=timeout_s)
            heavy = over_limit(new) if over_limit is not None and new["status"] == "success" else None
            status = "over_mass" if heavy else new["status"]
            steps.append({"kind": "rebuild", "k": n, "t0": t0, "t1": time.time(), "status": status})
            runlog.write("cad_rebuild", k=n, status=status, script=new.get("script_path"))
            if new["status"] != "success":
                notes.append(f"rebuild {n} failed at the CAD gate")
                break
            if heavy:                      # it cannot pass: ask again from the design it was made from
                mass, too_heavy_why = heavy
                rejected += 1
                notes.append(f"rebuild {n} rejected: {mass:.0f} g is over the mass limit")
                continue
            too_heavy_why = None
            new["attempts"] = designs[-1].get("attempts", []) + new.get("attempts", [])
            designs.append(new)
            numbers.append(n)
            item = look(len(designs) - 1)
    except stopper.Stopped as e:           # stopped, or the call could not be made: the designs made so far stand
        notes.append(f"stopped: {e}")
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
    summary = {"rebuilds": len(designs) - 1, "kept": "original" if keep == 0 else f"rebuild{numbers[keep]}",
               "final": look_summary(numbers[keep], looks[keep]) if looks else None,
               "looks": [look_summary(numbers[i], it) for i, it in enumerate(looks)], "notes": notes,
               "steps": steps, "running": False}
    runlog.write("cad_review", kept=summary["kept"], rebuilds=summary["rebuilds"], final=summary["final"],
                 notes=notes)
    try:
        (folder / "cad_review.json").write_text(json.dumps(summary, indent=2))
    except OSError as e:
        runlog.write("write_failed", file=str(folder / "cad_review.json"), error=repr(e))
    brief = {"rebuilds": summary["rebuilds"], "kept": summary["kept"], "notes": notes,
             "verdict": (summary["final"] or {}).get("verdict"), "code_flagged": (summary["final"] or {}).get("code_flagged"),
             "issues": (summary["final"] or {}).get("issues", [])[:3]}
    return chosen, brief
