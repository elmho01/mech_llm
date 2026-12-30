"""CAD picture review: look at a new design before setup, and have it rebuilt when it looks wrong.

    rec, summary = review_design(job, rec, folder, rounds=3)

The part is drawn from four sides, a cloud model (role cad_check) compares the pictures with the brief, and code
measures the part against the envelope and the keep-out boxes. When either finds a problem the Builder gets its script
back with the findings, at most `rounds` times. The best design seen is kept.

The review is advice: an error in it keeps the design as it was, and nothing here raises. measure_fit() is also used on
its own by the design stage, in every mode.

Files, in the design's tryN folder:
    cad_review/lookK/        pictures and review.json of each look (look0: the design as built)
    rebuildK/                the Builder's files of each rebuild
    cad_review.json          what was found and kept; rewritten after every step, for the live page
"""
import base64
import json
import pathlib
import re
import tempfile
import time
from typing import Literal

from pydantic import BaseModel

from agents.builder import run_design
from core import loading
from core import llm
from core import processes
from core import runlog
from core.processes import run_harness

ENVELOPE_TOL_MM = 0.1           # how far a part may reach past its envelope
KEEP_OUT_TOL_MM3 = 1.0          # how much of it may lie inside a keep-out box (touching a box is 0)
VIEWS = ["iso", "side", "top", "end"]
SYSTEM = loading.prompt("cad_check", "system")


class Issue(BaseModel):
    kind: Literal["outside_envelope", "keep_out", "wrong_orientation", "missing_feature",
                  "disconnected_or_floating", "does_not_match_intent", "interface_wrong",
                  "stray_protrusion", "thin_or_fragile_feature", "unnatural_shape", "other"]
    severity: Literal["minor", "major"]
    where: str       # which part of the model, in words and coordinates
    evidence: str    # which picture shows it and what is seen


class Review(BaseModel):
    """What the model answers."""
    verdict: Literal["ok", "fix"]
    summary: str
    issues: list[Issue]
    builder_hint: str


# ---------------- the code check: envelope and keep-out ----------------
def _harness(spec):
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "spec.json"
        path.write_text(json.dumps(spec))
        return run_harness("cadcheck", [path], timeout_s=300)


def measure_fit(step, job):
    """({"flagged", "overshoot_mm", "keep_out_overlap"}, None) for the part in a STEP file, or (None, why it could not
    be measured)."""
    r = job.requirements
    res = _harness({"task": "fit", "step_path": str(step), "keep_out": [k.model_dump() for k in r.keep_out]})
    if not res["ok"]:
        return None, str(res["error"])[-500:]
    box, inside = res["data"]["bbox"], res["data"]["keep_out_mm3"]
    over = {}
    for axis, low, high in zip("xyz", box["lo"], box["hi"]):
        allowed_low, allowed_high = getattr(r.envelope, axis)
        if allowed_low - low > ENVELOPE_TOL_MM:
            over[f"{axis} min"] = round(allowed_low - low, 2)
        if high - allowed_high > ENVELOPE_TOL_MM:
            over[f"{axis} max"] = round(high - allowed_high, 2)
    overlap = [{**keep.model_dump(), "volume_mm3": round(v, 1)} for keep, v in zip(r.keep_out, inside)
               if v > KEEP_OUT_TOL_MM3]
    return {"flagged": bool(over or overlap), "overshoot_mm": over, "keep_out_overlap": overlap}, None


def fit_problems(fit):
    """The problems measure_fit found, one line each, for the Builder."""
    lines = []
    if fit["overshoot_mm"]:
        lines.append("- measured: the part's bounding box leaves the allowed envelope by (mm) "
                     + ", ".join(f"{k} {v}" for k, v in fit["overshoot_mm"].items()))
    for k in fit["keep_out_overlap"]:
        lines.append(f"- measured: {k['volume_mm3']} mm3 of the part is inside the keep-out box x {k['x']}, "
                     f"y {k['y']}, z {k['z']}")
    return lines


# ---------------- the model's look ----------------
def image_block(path):
    data = base64.b64encode(pathlib.Path(path).read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def _without_scripts(text):
    return re.sub(r"```.*?```\n?", "", text or "", flags=re.S).strip()


def brief_text(job, box, context):
    """context: what the Builder was told after its brief on this launch (a retry's reason, a controller note)."""
    lines = []
    if job.request:
        lines += ["What the user originally asked for, in their words:", job.request, "",
                  "The design below is one way of answering that request.", ""]
    lines += ["What the Builder was asked to make (its whole prompt):", "", job.builder_prompt(), ""]
    later = _without_scripts(context)
    if later:
        lines += ["Later instructions the Builder was given for this design:", "", later, ""]
    extent = ", ".join(f"{a} {low:.1f} to {high:.1f}" for a, low, high in zip("xyz", box["lo"], box["hi"]))
    return "\n".join(lines + [f"Measured extent of the part in mm: {extent}", "",
                              "Review the pictures against this brief."])


def look_at(step, script, job, out, context):
    """Pictures, code check and model review of one design. Returns {"code", "review", ...}, or a dict with "error",
    and writes it to <out>/review.json."""
    out.mkdir(parents=True, exist_ok=True)
    item = {"design_id": job.design_id, "step": str(step), "script": str(script), "dir": str(out)}
    r = job.requirements
    drawn = _harness({"task": "render", "step_path": str(step), "out_dir": str(out), "views": VIEWS,
                      "envelope": r.envelope.model_dump(), "keep_out": [k.model_dump() for k in r.keep_out]})
    fit, why = measure_fit(step, job) if drawn["ok"] else (None, None)
    if not drawn["ok"]:
        item["error"] = "pictures: " + drawn["error"][-500:]
    elif fit is None:
        item["error"] = "fit check: " + why
    else:
        images, box = drawn["data"]["images"], drawn["data"]["bbox"]
        item.update(images=images, extent=box, code=fit)
        content = [{"type": "text", "text": brief_text(job, box, context)}]
        for view, path in images.items():
            content += [{"type": "text", "text": f"Picture: {view}"}, image_block(path)]
        try:
            reply = llm.complete("cad_check", [{"role": "system", "content": SYSTEM},
                                               {"role": "user", "content": content}], schema=Review)
            item.update(review=Review.model_validate(reply.json()).model_dump(), usd=reply.usd)
        except Exception as e:
            item["error"] = "model: " + repr(e)[:500]
    (out / "review.json").write_text(json.dumps(item, indent=2))
    return item


def needs_fix(item):
    """The model said fix, or the code check flagged the part. False for a look that failed."""
    return "error" not in item and (item["review"]["verdict"] == "fix" or item["code"]["flagged"])


def badness(item):
    """Smaller is better: a part that fits always beats one that does not, then fewer major findings."""
    return item["code"]["flagged"], sum(i["severity"] == "major" for i in item["review"]["issues"])


def look_summary(k, item):
    if "error" in item:
        return {"look": k, "error": item["error"][:200]}
    r, c = item["review"], item["code"]
    return {"look": k, "verdict": r["verdict"], "code_flagged": c["flagged"], "overshoot_mm": c["overshoot_mm"],
            "issues": [f"{i['severity']} {i['kind']}: {i['where']}"[:140] for i in r["issues"]][:5]}


# ---------------- the rebuild ----------------
def rebuild_prompt(script, item, context, over_mass):
    """What a rebuild is told: the launch's own instructions, the script with the findings, and why the last rebuild was
    rejected (over_mass)."""
    problems = [f"- ({i['severity']}) {i['kind']} at {i['where']}: {i['evidence']}" for i in item["review"]["issues"]]
    problems += fit_problems(item["code"])
    hint = item["review"]["builder_hint"]
    advice = loading.fill(loading.prompt("builder", "reviewer_advice_line"), hint=hint) + "\n" if hint else ""
    parts = [loading.fill(loading.prompt("builder", "rebuild_after_picture_review"), script=script.read_text(),
                          problems="\n".join(problems), advice=advice)]
    if context:                 # without its script: the Builder must see one script only, the current one
        parts.insert(0, loading.fill(loading.prompt("builder", "rebuild_earlier_instructions"),
                                     instructions=_without_scripts(context)))
    if over_mass:
        parts.append(loading.fill(loading.prompt("builder", "rebuild_over_mass"), why=over_mass))
    return "\n\n".join(parts)


class _ReviewRun:
    """The looks and rebuilds of one design."""

    def __init__(self, job, rec, folder, context):
        self.job, self.folder, self.context = job, folder, context
        self.designs = [rec]        # the design records looked at
        self.numbers = [0]          # the rebuild that made each (0: the design as built)
        self.looks = []             # what each look found
        self.notes, self.steps = [], []

    def save(self, **fields):
        """cad_review.json, for the live page."""
        try:
            (self.folder / "cad_review.json").write_text(json.dumps({**fields, "steps": self.steps}, indent=2))
        except OSError as e:
            runlog.write("write_failed", file=str(self.folder / "cad_review.json"), error=repr(e))

    def look(self):
        """Look at the newest design."""
        n, script = self.numbers[-1], pathlib.Path(self.designs[-1]["script_path"])
        self.save(running=True, now=f"CAD review {n + 1}", now_at=time.time())
        t0, out = time.time(), self.folder / "cad_review" / f"look{n}"
        item = look_at(script.with_suffix(".step"), script, self.job, out, self.context)
        self.looks.append(item)
        runlog.write("cad_look", look=n, needs_fix=needs_fix(item), result=item)
        self.steps.append({"kind": "look", "t0": t0, "t1": time.time(), **look_summary(n, item),
                           "summary": (item.get("review") or {}).get("summary", "")[:400],
                           "image": str(out / "iso.png")})
        return item

    def run(self, rounds, over_limit, seed, **builder):
        item, over_mass, rejected = self.look(), None, 0
        for n in range(1, rounds + 1):
            if not needs_fix(item):
                return
            self.save(running=True, now=f"Redesign {n}", now_at=time.time())
            t0 = time.time()
            prompt = rebuild_prompt(pathlib.Path(self.designs[-1]["script_path"]), item, self.context, over_mass)
            # another seed after a rejection, so the same answer does not come back
            new = run_design(self.job.builder_prompt(), workdir=self.folder / f"rebuild{n}",
                             design_id=self.job.design_id, parent_context=prompt,
                             seed=None if seed is None else seed + 101 * rejected, **builder)
            heavy = over_limit(new) if new["status"] == "success" else None
            status = "over_mass" if heavy else new["status"]
            self.steps.append({"kind": "rebuild", "k": n, "t0": t0, "t1": time.time(), "status": status})
            runlog.write("cad_rebuild", k=n, status=status, script=new.get("script_path"))
            if new["status"] != "success":
                self.notes.append(f"rebuild {n} failed at the CAD gate")
                return
            if heavy:                      # it cannot pass: ask again from the design it was made from
                mass, over_mass = heavy
                rejected += 1
                self.notes.append(f"rebuild {n} rejected: {mass:.0f} g is over the mass limit")
                continue
            over_mass = None
            new["attempts"] = self.designs[-1].get("attempts", []) + new.get("attempts", [])
            self.designs.append(new)
            self.numbers.append(n)
            item = self.look()

    def best(self):
        """The index of the best design (the earliest on a tie). A look that failed does not count."""
        scored = [(badness(item), i) for i, item in enumerate(self.looks) if "error" not in item]
        return min(scored)[1] if scored else 0


def review_design(job, rec, folder, *, rounds, context, over_limit, seed, **builder):
    """(the design record to carry on with, a short summary).

    context: the text the design was launched with. over_limit(record): (mass, why) for a design over the mass limit,
    else None; such a rebuild is never kept. builder: options for run_design."""
    folder = pathlib.Path(folder)
    review = _ReviewRun(job, rec, folder, context)
    try:
        review.run(rounds, over_limit, seed, **builder)
    except processes.Stopped as e:         # the campaign ended: the designs made so far stand
        review.notes.append(f"stopped: {e}")
    except Exception as e:                 # the review is advice: never lose the design
        review.notes.append("review stopped: " + repr(e)[:300])

    keep = review.best()
    chosen, number = review.designs[keep], review.numbers[keep]
    if keep > 0:                           # the later stages read <folder>/<design_id>/record.json
        record = folder / job.design_id / "record.json"
        record.with_name("record_pre_review.json").write_text(record.read_text())
        record.write_text(json.dumps(chosen, indent=2))
    final = look_summary(number, review.looks[keep]) if review.looks else {}
    kept = f"rebuild{number}" if number else "original"
    summary = {"rebuilds": len(review.designs) - 1, "kept": kept, "notes": review.notes}
    runlog.write("cad_review", final=final, **summary)
    review.save(running=False, final=final, **summary,
                looks=[look_summary(n, item) for n, item in zip(review.numbers, review.looks)])
    return chosen, {**summary, "verdict": final.get("verdict"), "code_flagged": final.get("code_flagged"),
                    "issues": final.get("issues", [])[:3]}
