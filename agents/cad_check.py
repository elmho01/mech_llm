"""Test bench: can a cloud model look at pictures of a CAD design and catch what the code checks miss?

The campaign does not call this file's main(); cad_review.py reuses its check() and rebuild_context(). It reads designs a campaign already made, draws pictures of
each one, sends them with the design's brief to a cloud model, and writes down what the model says next
to what the code check (envelope and keep-out) says.

    python -m agents.cad_check runs/campaigns/1210_225448                 every design in a campaign folder
    python -m agents.cad_check runs/campaigns/1210_225448/288b4a76       one design folder (it holds job.json)
    python -m agents.cad_check CAMPAIGN --limit 3                        the first 3 designs only
    python -m agents.cad_check CAMPAIGN --dry-run                        draw the pictures and run the code check,
                                                                  no model call (look at the pictures first)
    python -m agents.cad_check CAMPAIGN --faults                         also check deliberately damaged copies of
                                                                  each design (shift, rotate, grow, stray): the
                                                                  design's script plus one damaging line;
                                                                  the model should flag every one of them
    python -m agents.cad_check CAMPAIGN --rebuild                        rebuild designs the model flags (or the
                                                                  code check flags) from their script and
                                                                  the findings, and check the new design;
                                                                  at most --max-rebuilds (default 3), the
                                                                  campaign's own designs first
    options: --max-rebuilds N, --model MODEL (default: the cad_check role in llm_config.json, Haiku 5.5),
             --views iso side top end, --out DIR

Results go to runs/cadcheck/<time>/: one folder per design with its pictures and review.json,
summary.json, and report.html (pictures and verdicts side by side). The tokens and dollars of the model calls are
printed at the end.
"""
import argparse
import base64
import datetime
import html
import json
import os
import pathlib
import re
import sys
import tempfile
from typing import Literal
from urllib.parse import quote

from pydantic import BaseModel

from core import checks
from core import llm
from core import meter
from core import prompt_files
from stages.tools import build
from core.runner import run_harness
from core.schemas import JobSpec

VIEWS = ("iso", "side", "top", "end")
# damaged copies made by --faults, and the issue kinds that count as the model naming the damage
FAULTS = {"shift": {"outside_envelope"},
          "rotate": {"wrong_orientation", "outside_envelope"},
          "grow": {"outside_envelope"},
          "stray": {"stray_protrusion", "thin_or_fragile_feature", "unnatural_shape"}}

SYSTEM = prompt_files.get("cad_check", "system")


class Issue(BaseModel):
    kind: Literal["outside_envelope", "keep_out", "wrong_orientation", "missing_feature",
                  "disconnected_or_floating", "does_not_match_intent", "interface_wrong",
                  "stray_protrusion", "thin_or_fragile_feature", "unnatural_shape", "other"]
    severity: Literal["minor", "major"]
    where: str       # which part of the model, in words and coordinates
    evidence: str    # which picture shows it and what is seen


class Review(BaseModel):
    verdict: Literal["ok", "fix"]
    summary: str
    issues: list[Issue]
    builder_hint: str


# ---------------- finding designs ----------------
def find_designs(paths):
    """Design folders: a folder with job.json is one; otherwise its subfolders that have one."""
    out = []
    for p in map(pathlib.Path, paths):
        if (p / "job.json").is_file():
            out.append(p)
        else:
            out += sorted(c for c in p.iterdir() if c.is_dir() and (c / "job.json").is_file())
    return out


def latest_design(folder, design_id):
    """The newest successful design a job made: {"step", "script", "record"}, else None."""
    tries = sorted((t for t in folder.glob("try*") if t.name[3:].isdigit()),
                   key=lambda t: int(t.name[3:]), reverse=True)
    for t in tries:
        rec_path = t / design_id / "record.json"
        if not rec_path.is_file():
            continue
        rec = json.loads(rec_path.read_text())
        if rec.get("status") != "success":
            continue
        script = rec_path.parent / pathlib.Path(rec["script_path"]).name   # records hold the path of the run
        step = script.with_suffix(".step")
        if step.is_file():
            return {"step": step, "script": script, "record": rec}
    return None


# ---------------- pictures and the code check ----------------
def harness(spec, book=False):
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "spec.json"
        p.write_text(json.dumps(spec))
        return run_harness("cadcheck", [p], timeout_s=300, book=book)


def render_images(step, out_dir, job, views):
    r = job.requirements
    return harness({"task": "render", "step_path": str(step), "out_dir": str(out_dir), "views": list(views),
                    "envelope": r.envelope.model_dump(), "keep_out": [k.model_dump() for k in r.keep_out]})


def code_check(lo, hi, inside, job):
    """What plain code says: how far the part's bounding box leaves the envelope, and which keep-out boxes hold
    some of the solid. inside: the volume of the part inside each keep-out box (mm3), in the job's order."""
    tol = checks.load("fit")
    r = job.requirements
    over = {}
    for i, a in enumerate("xyz"):
        e = getattr(r.envelope, a)
        if e[0] - lo[i] > tol["envelope_tol_mm"]:
            over[f"{a} min"] = round(e[0] - lo[i], 2)
        if hi[i] - e[1] > tol["envelope_tol_mm"]:
            over[f"{a} max"] = round(hi[i] - e[1], 2)
    keep = [{**box.model_dump(), "volume_mm3": round(v, 1)} for box, v in zip(r.keep_out, inside)
            if v > tol["keep_out_tol_mm3"]]
    return {"flagged": bool(over or keep), "overshoot_mm": over, "keep_out_overlap": keep}


def measure_fit(step, job):
    """(code_check of the solid in a STEP file, None), or (None, why it could not be measured)."""
    res = harness({"task": "fit", "step_path": str(step),
                   "keep_out": [k.model_dump() for k in job.requirements.keep_out]}, book=True)
    if not res["ok"]:
        return None, str(res["error"])[-500:]
    d = res["data"]
    return code_check(d["bbox"]["lo"], d["bbox"]["hi"], d["keep_out_mm3"], job), None


def fit_problems(fit):
    """The measured problems of a code_check result, one line each, for the Builder."""
    lines = []
    if fit["overshoot_mm"]:
        lines.append("- measured: the part's bounding box leaves the allowed envelope by (mm) "
                     + ", ".join(f"{k} {v}" for k, v in fit["overshoot_mm"].items()))
    for k in fit["keep_out_overlap"]:
        lines.append(f"- measured: {k['volume_mm3']} mm3 of the part is inside the keep-out box x {k['x']}, "
                     f"y {k['y']}, z {k['z']}")
    return lines


# ---------------- the model call ----------------
def plan_request(folder):
    """The request a campaign was planned from (plan.json beside the design folders), for jobs saved before
    JobSpec carried it."""
    try:
        return json.loads((pathlib.Path(folder).parent / "plan.json").read_text()).get("request", "")
    except (OSError, ValueError, AttributeError):
        return ""


def brief_text(job, lo, hi, context=None):
    """context: what the Builder was told after its brief on this launch (a redesign's reason, a controller note)."""
    ext = ", ".join(f"{a} {l:.1f} to {h:.1f}" for a, l, h in zip("xyz", lo, hi))
    asked = (["What the user originally asked for, in their words:", job.request, "",
              "The design below is one way of answering that request.", ""] if job.request else [])
    later = re.sub(r"```.*?```\n?", "", context or "", flags=re.S).strip()     # without the earlier script
    later = ["Later instructions the Builder was given for this design:", "", later, ""] if later else []
    return "\n".join(asked + ["What the Builder was asked to make (its whole prompt):", "", job.builder_prompt(), ""]
                     + later + [f"Measured extent of the part in mm: {ext}", "",
                                "Review the pictures against this brief."])


def image_block(path):
    data = base64.b64encode(pathlib.Path(path).read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def ask(job, images, lo, hi, model, context=None):
    content = [{"type": "text", "text": brief_text(job, lo, hi, context)}]
    for view, path in images.items():
        content += [{"type": "text", "text": f"Picture: {view}"}, image_block(path)]
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
    reply = llm.complete("cad_check", messages, schema=Review, model=model)
    return Review.model_validate(reply.json()), reply


def check(label, step, job, out, args, expected=(), script=None, quiet=False, context=None):
    """Pictures, code check and model review of one STEP file. Returns a dict and writes review.json.
    quiet: print nothing."""
    d = out / label
    d.mkdir(parents=True, exist_ok=True)
    item = {"label": label, "design_id": job.design_id, "step": str(step), "dir": str(d),
            "expected": sorted(expected), "script": str(script) if script else None}
    r = render_images(step, d, job, args.views)
    fit, why = measure_fit(step, job) if r["ok"] else (None, None)
    if not r["ok"]:
        item["error"] = "pictures: " + r["error"][-500:]
    elif fit is None:
        item["error"] = "fit check: " + why
    else:
        images, box = r["data"]["images"], r["data"]["bbox"]
        item.update(images=images, extent={"lo": box["lo"], "hi": box["hi"]}, code=fit)
        if not args.dry_run:
            try:
                review, reply = ask(job, images, box["lo"], box["hi"], args.model, context)
            except Exception as e:
                item["error"] = "model: " + repr(e)[:500]
            else:
                item.update(review=review.model_dump(), usd=reply.usd,
                            tokens={"in": reply.input_tokens, "out": reply.output_tokens})
    (d / "review.json").write_text(json.dumps(item, indent=2))
    if not quiet:
        show(item)
    return item


def flag_text(c):
    if not c:
        return "n/a"
    if not c["flagged"]:
        return "ok"
    text = "FLAG " + ", ".join(f"{k} +{v}" for k, v in c["overshoot_mm"].items())
    return text + (f" keep-out x{len(c['keep_out_overlap'])}" if c["keep_out_overlap"] else "")


def show(item):
    c, r = item.get("code"), item.get("review")
    if "error" in item:
        print(f"  {item['label']:24s} ERROR {item['error'][:150]}", flush=True)
        return
    model = "(dry run)" if r is None else r["verdict"] + "  " + ", ".join(
        f"{i['kind']}({i['severity']})" for i in r["issues"])
    print(f"  {item['label']:24s} code: {flag_text(c):28s} model: {model}", flush=True)


# ---------------- damaged copies and rebuilds ----------------
def stray_lines(lo, hi, job):
    """Script lines that add a thin needle to the part: it starts on real material, 1.5 mm inside the outermost
    material point, and points toward the side of the envelope with the most room, so that it stays inside the
    envelope when it can (the plain bounding-box check then passes and only the pictures can catch it)."""
    env = (job.requirements.envelope.x, job.requirements.envelope.y, job.requirements.envelope.z)
    best = None
    for ax in range(3):
        for sg in (1, -1):
            e = env[ax]
            room = 0.0 if not e else (e[1] - hi[ax] if sg > 0 else lo[ax] - e[0])
            if best is None or room > best[0]:
                best = (room, ax, sg)
    room, ax, sg = best
    size = max(h - l for l, h in zip(lo, hi))
    length = 0.15 * (hi[2] - lo[2])
    if room >= 8:
        length = min(length, 0.9 * room)      # clean test: the needle stays inside the envelope
    radius = max(0.5, 0.003 * size)
    return (
        f"_s = result.val()\n"
        f"_lo, _hi, _ax, _sg = {list(lo)!r}, {list(hi)!r}, {ax}, {sg}\n"
        f"_o = [a for a in range(3) if a != _ax]\n"
        f"_p = None\n"
        f"for _k in range(25):\n"
        f"    _t = (_hi[_ax] if _sg > 0 else _lo[_ax]) - _sg * (_hi[_ax] - _lo[_ax]) * _k / 24.0\n"
        f"    for _i in range(9):\n"
        f"        for _j in range(9):\n"
        f"            _q = [0.0, 0.0, 0.0]\n"
        f"            _q[_ax] = _t\n"
        f"            _q[_o[0]] = _lo[_o[0]] + (_hi[_o[0]] - _lo[_o[0]]) * (_i + 0.5) / 9.0\n"
        f"            _q[_o[1]] = _lo[_o[1]] + (_hi[_o[1]] - _lo[_o[1]]) * (_j + 0.5) / 9.0\n"
        f"            if _p is None and _s.isInside(cq.Vector(*_q)):\n"
        f"                _p = _q\n"
        f"    if _p is not None:\n"
        f"        break\n"
        f"if _p is None:\n"
        f"    raise ValueError('cad_check: no material point found for the stray needle')\n"
        f"_d = [0.0, 0.0, 0.0]\n"
        f"_d[_ax] = float(_sg)\n"
        f"_b = [_p[_m] - 1.5 * _d[_m] for _m in range(3)]\n"
        f"result = result.union(cq.Solid.makeCylinder({radius:.2f}, {length + 1.5:.1f}, cq.Vector(*_b), cq.Vector(*_d)))")


def damage_script(script, kind, lo, hi, job):
    """The design's script with one line added at the end that damages its result."""
    cx, cy, cz = [(a + b) / 2 for a, b in zip(lo, hi)]
    ex = job.requirements.envelope.x
    lines = {
        "shift": f"result = result.translate(({0.4 * (ex[1] - ex[0]):.1f}, 0, 0))",
        "rotate": f"result = result.rotate(({cx:.3f}, {cy:.3f}, 0), ({cx:.3f}, {cy:.3f}, 1), 90)",
        "stray": stray_lines(lo, hi, job),
        "grow": (f"result = result.newObject([result.val().translate(cq.Vector({-cx:.3f}, {-cy:.3f}, {-cz:.3f}))"
                 f".scale(1.6).translate(cq.Vector({cx:.3f}, {cy:.3f}, {cz:.3f}))])")}
    return script.read_text().rstrip() + f"\n\n# damage added by cad_check.py: {kind}\n{lines[kind]}\n"


def make_fault(script, kind, dest, lo, hi, job):
    """Write the damaged script next to dest and build it. Returns (build result, script path)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    py = dest.with_suffix(".py")
    py.write_text(damage_script(script, kind, lo, hi, job))
    return build(str(py), str(dest)), py


def needs_fix(item):
    """The model said fix, or the code check flagged the part."""
    return "review" in item and "code" in item and (item["review"]["verdict"] == "fix" or item["code"]["flagged"])


def rebuild_context(script, item):
    problems = [f"- ({i['severity']}) {i['kind']} at {i['where']}: {i['evidence']}" for i in item["review"]["issues"]]
    problems += fit_problems(item["code"])
    hint = item["review"]["builder_hint"]
    advice = prompt_files.fill(prompt_files.get("builder", "reviewer_advice_line"), hint=hint) + "\n" if hint else ""
    return prompt_files.fill(prompt_files.get("builder", "rebuild_after_picture_review"),
                             script=script.read_text(), problems="\n".join(problems), advice=advice)


def rebuild(item, job, out, args):
    """Ask the Builder again with the script and the findings; check the new design the same way."""
    from agents import repair_loop
    label = f"{item['label']}__fixed"
    d = out / label
    d.mkdir(parents=True, exist_ok=True)
    context = rebuild_context(pathlib.Path(item["script"]), item)
    (d / "rebuild_prompt.txt").write_text(job.builder_prompt() + "\n\n" + context)
    before = {"code": item["code"], "verdict": item["review"]["verdict"]}
    print(f"  rebuilding {item['label']} with the findings ...", flush=True)
    rec = repair_loop.run_design(job.builder_prompt(), max_attempts=job.attempt_budget,
                                 workdir=str(out / "rebuilt"), parent_context=context, seed=job.seed,
                                 design_id=f"{item['label']}_fix")
    if rec["status"] != "success":
        print(f"  {label:24s} the Builder could not make a valid design", flush=True)
        new = {"label": label, "design_id": job.design_id, "dir": str(d), "rebuild_of": item["label"],
               "before": before, "error": "rebuild failed at the CAD gate", "expected": []}
    else:
        script = pathlib.Path(rec["script_path"])
        new = check(label, script.with_suffix(".step"), job, out, args, script=script)
        new.update(rebuild_of=item["label"], before=before)
    (d / "review.json").write_text(json.dumps(new, indent=2))
    return new


# ---------------- report ----------------
def write_report(out, items):
    rows = []
    for it in items:
        imgs = "".join(f"<img src='{quote(os.path.relpath(p, out))}' style='width:24%'>"
                       for p in (it.get("images") or {}).values())
        c, r = it.get("code"), it.get("review")
        lines = [f"<h3>{html.escape(it['label'])}</h3>", imgs]
        if it.get("expected"):
            lines.append(f"<p><b>damaged on purpose</b>: the model should name {html.escape(', '.join(it['expected']))}</p>")
        if it.get("rebuild_of"):
            b = it["before"]
            links = f"<a href='{quote(os.path.relpath(it['dir'], out))}/rebuild_prompt.txt'>prompt sent to the Builder</a>"
            if it.get("script"):
                links += f", <a href='{quote(os.path.relpath(it['script'], out))}'>new script</a>"
            lines.append(f"<p><b>rebuild of {html.escape(it['rebuild_of'])}</b>; before: code check "
                         f"{html.escape(flag_text(b['code']))}, model {b['verdict']}. {links}</p>")
        if c:
            lines.append("<p><b>code check</b>: " + (html.escape(json.dumps(c)) if c["flagged"] else "ok") + "</p>")
        if r:
            lines.append(f"<p><b>model</b>: {r['verdict']}: {html.escape(r['summary'])}</p><ul>")
            lines += [f"<li>{i['kind']} ({i['severity']}) at {html.escape(i['where'])}: {html.escape(i['evidence'])}</li>"
                      for i in r["issues"]]
            lines.append("</ul>")
            if r["builder_hint"]:
                lines.append(f"<p><b>advice to the Builder</b>: {html.escape(r['builder_hint'])}</p>")
        if it.get("error"):
            lines.append(f"<p style='color:#b00'>{html.escape(it['error'])}</p>")
        rows.append("\n".join(lines))
    (out / "report.html").write_text("<!doctype html><meta charset=utf-8><title>CAD check</title>"
                                     "<body style='font-family:sans-serif;max-width:1400px'>\n" + "\n<hr>\n".join(rows))


def tally(items):
    """Counts that answer the test's questions."""
    real = [i for i in items if "review" in i and not i.get("expected") and "rebuild_of" not in i]
    dmg = [i for i in items if "review" in i and i.get("expected")]
    print("\nSummary")
    if real:
        print(f"  designs from the campaign: {len(real)}, the model said fix for "
              f"{sum(i['review']['verdict'] == 'fix' for i in real)}, the code check flagged "
              f"{sum(i['code']['flagged'] for i in real)}")
        both = sum(i['review']['verdict'] == 'fix' and i['code']['flagged'] for i in real)
        print(f"  flagged by both: {both}; model only: "
              f"{sum(i['review']['verdict'] == 'fix' and not i['code']['flagged'] for i in real)}; code only: "
              f"{sum(i['review']['verdict'] != 'fix' and i['code']['flagged'] for i in real)}")
    if dmg:
        caught = sum(i["review"]["verdict"] == "fix" for i in dmg)
        named = sum(any(x["kind"] in i["expected"] for x in i["review"]["issues"]) for i in dmg)
        print(f"  damaged copies: {len(dmg)}, model said fix for {caught}, named the right kind for {named}, "
              f"code check flagged {sum(i['code']['flagged'] for i in dmg)}")
    for i in items:
        if "rebuild_of" in i:
            b = i["before"]
            after = (f"code {flag_text(i['code'])}, model {i['review']['verdict']}" if "review" in i
                     else i.get("error", "n/a"))
            print(f"  rebuild of {i['rebuild_of']}: before code {flag_text(b['code'])}, model {b['verdict']}; "
                  f"after {after}")


# ---------------- main ----------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", help="design folders (with job.json) or campaign folders")
    ap.add_argument("--model", help="cloud model ID; default is the cad_check role in llm_config.json")
    ap.add_argument("--views", nargs="+", choices=VIEWS, default=list(VIEWS))
    ap.add_argument("--limit", type=int, help="check only the first N designs")
    ap.add_argument("--faults", nargs="*", choices=list(FAULTS), default=None,
                    help="also check damaged copies (no names: all of them)")
    ap.add_argument("--rebuild", action="store_true", help="rebuild designs the model or the code check flags")
    ap.add_argument("--max-rebuilds", type=int, default=3, help="most rebuilds per run (each is a local Builder run)")
    ap.add_argument("--dry-run", action="store_true", help="pictures and code check only, no model call")
    ap.add_argument("--out", help="output folder (default runs/cadcheck/<time>)")
    args = ap.parse_args(argv)
    missing = [p for p in args.paths if not pathlib.Path(p).exists()]
    if missing:
        ap.error(f"not found: {', '.join(missing)}")
    stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
    spent = meter.Meter()                       # what the model calls of this check use
    meter.CURRENT.set(spent)
    out = pathlib.Path(args.out or f"runs/cadcheck/{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    faults = list(FAULTS) if args.faults == [] else (args.faults or [])

    folders = find_designs(args.paths)[:args.limit]
    if not folders:
        ap.error("no design folders (with job.json) found")
    print(f"{len(folders)} designs, output in {out}", flush=True)
    items, queue = [], []
    for folder in folders:
        job = JobSpec.model_validate_json((folder / "job.json").read_text())
        if not job.request:
            job = job.model_copy(update={"request": plan_request(folder)})
        found = latest_design(folder, job.design_id)
        if found is None:
            print(f"  {job.design_id:24s} no successful design saved, skipped", flush=True)
            continue
        item = check(job.design_id, found["step"], job, out, args, script=found["script"])
        items.append(item)
        queue.append((item, job))
        if "extent" not in item:
            continue
        lo, hi = item["extent"]["lo"], item["extent"]["hi"]
        for kind in faults:
            label = f"{job.design_id}__{kind}"
            dest = out / label / f"{kind}.step"
            res, py = make_fault(found["script"], kind, dest, lo, hi, job)
            if not res["ok"]:
                why = res.get("error") or "; ".join(res.get("problems", []))
                print(f"  {label:24s} could not make the damaged copy: {why[-200:]}", flush=True)
                continue
            fitem = check(label, dest, job, out, args, expected=FAULTS[kind], script=py)
            items.append(fitem)
            queue.append((fitem, job))

    todo = [(it, j) for it, j in queue if needs_fix(it)]
    todo.sort(key=lambda t: bool(t[0]["expected"]))        # the campaign's own designs first
    if args.rebuild and todo:
        print(f"\n{len(todo)} flagged, rebuilding {min(len(todo), args.max_rebuilds)} (--max-rebuilds)", flush=True)
        for it, j in todo[:args.max_rebuilds]:
            items.append(rebuild(it, j, out, args))

    (out / "summary.json").write_text(json.dumps(items, indent=2))
    write_report(out, items)
    if not args.dry_run:
        tally(items)
        used = spent.totals()
        print(f"\nmodel calls: {used['cloud_tokens']} cloud tokens, {used['local_tokens']} local tokens, "
              f"${used['usd']:.4f}")
    print(f"\nreport: {out / 'report.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
