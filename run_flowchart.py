"""A flowchart of a finished step 9 run: one lane per design, left to right: design, solve, retry or refine,
outcome. Written as one self-contained SVG (white background, no other files needed).

It reads only what the run left in its folder (the folder given to run_campaign as workdir):
  <design_id>/job.json            the limits (requirements)
  <design_id>/stages/NN_*.json    every launch: stage, status, seconds, fidelity, error
  <design_id>/result.json         the design's final result
  events.txt                      when each design was queued, what you typed, how the campaign ended

Use:
  python step9_test.py run ...                  writes <run folder>/flowchart.svg at the end of every run
  python run_flowchart.py [RUN_FOLDER]          writes it for a finished run (the newest one when no folder is given)
  in a notebook cell:
      from run_flowchart import show
      show()                                    # newest run under runs/step9/jobs, or show("runs/step9/jobs/<stamp>/<case>")

Colours: teal meets every limit, amber misses by little (summed miss up to 30% of the limits), red failed or far
off, gray a step, or no result. The 30% is the same starting value as the controller's fix candidates.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
from html import escape

NEAR = 0.30
X = (104, 236, 368, 500)                       # left edge of the four boxes of a lane
BOX_W, BOX_H, LANE_STEP, TOP = 120, 40, 54, 44
FONT = "Helvetica, Arial, sans-serif"
COLORS = {                                     # fill, stroke and subtitle, title
    "teal": ("#E1F5EE", "#0F6E56", "#085041"),
    "red": ("#FCEBEB", "#A32D2D", "#791F1F"),
    "amber": ("#FAEEDA", "#854F0B", "#633806"),
    "gray": ("#F1EFE8", "#5F5E5A", "#444441"),
}
HEADERS = ("Design", "Solve", "Retry or refine", "Outcome")


def _json(path):
    try:
        return json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        return None


def _stage_records(design_dir):
    out = []
    for p in sorted((design_dir / "stages").glob("*.json")):
        d = _json(p)
        if isinstance(d, dict):
            out.append(d)
    return out


def _secs(rec):
    return sum(v for v in (rec.get("seconds") or {}).values() if isinstance(v, (int, float)))


def _short_error(rec):
    err = rec.get("error") or ""
    if "mesh too fine" in err:
        return "mesh too fine"
    if "element quality" in err or "inverted" in err:
        return "bad elements"
    return str(rec.get("reason") or rec.get("status") or "failed").replace("_", " ")[:15]


def _limits(run_dir):
    """The three limits of the brief, from the first job.json that has them."""
    for p in sorted(run_dir.glob("*/job.json")):
        req = (_json(p) or {}).get("requirements") or {}
        try:
            lim = {k: float(req[k]) for k in ("max_disp_mm", "max_mass_g", "min_safety_factor")}
        except (KeyError, TypeError, ValueError):
            continue
        if all(v > 0 for v in lim.values()):
            return lim
    return None


def _outcome(design_dir, stages, limits):
    """(colour, title, subtitle) of a design's final result."""
    res = _json(design_dir / "result.json") or {}
    status = res.get("status")
    metrics = (res.get("metrics") or {}) if status == "success" else {}
    if not metrics:                                       # no final record yet: the last good solve, if any
        good = [s for s in stages if s.get("stage") == "solve" and s.get("status") == "success"]
        if good:
            metrics = ((good[-1].get("result") or {}).get("metrics")) or {}
    try:
        disp = float(metrics["max_disp_mm"])
        mass = float(metrics["mass_g"])
        sf = float(metrics["safety_factor"])
    except (KeyError, TypeError, ValueError):
        if status in ("cancelled", "failed"):
            reason = str(res.get("reason") or "")
            reason = reason[len("campaign_"):] if reason.startswith("campaign_") else reason
            return ("gray" if status == "cancelled" else "red"), status.capitalize(), reason.replace("_", " ")[:15]
        return "gray", "No result", "still running" if stages else "never started"
    title = f"{disp:.3g} mm"
    if limits is None:
        return "gray", title, f"SF {sf:.2f}"
    miss = (max(0.0, disp - limits["max_disp_mm"]) / limits["max_disp_mm"]
            + max(0.0, mass - limits["max_mass_g"]) / limits["max_mass_g"]
            + max(0.0, limits["min_safety_factor"] - sf) / limits["min_safety_factor"])
    if miss <= 1e-6:
        return "teal", title, "feasible"
    if miss <= NEAR:
        return "amber", title, "near miss"
    if mass > limits["max_mass_g"]:
        return "red", title, f"{mass:.0f} g, over"
    if sf < limits["min_safety_factor"]:
        return "red", title, f"SF {sf:.2f}"
    return "red", title, "too soft"


def _lane(design_dir, limits):
    """Four boxes (or None for a box this design never reached), each (colour, title, subtitle)."""
    stages = _stage_records(design_dir)
    designs = [s for s in stages if s.get("stage") == "design"]
    setups = [s for s in stages if s.get("stage") == "setup"]
    solves = [s for s in stages if s.get("stage") == "solve"]
    good = [s for s in solves if s.get("status") == "success"]
    boxes = [None, None, None, None]
    if designs:
        first = designs[0]
        ok = first.get("status") == "success"
        boxes[0] = ("teal" if ok else "red", f"Design {_secs(first):.0f} s", "built" if ok else _short_error(first))
    if solves:
        s = solves[0]
        ok = s.get("status") == "success"
        boxes[1] = ("teal" if ok else "red", f"Solve {s.get('fidelity') or ''}".strip(),
                    f"{_secs(s):.0f} s" if ok else _short_error(s))
    elif setups:
        last = setups[-1]
        boxes[1] = ("gray", "Face select", "no solve") if last.get("status") == "success" else \
                   ("red", "Face select", _short_error(last))
    rebuilds, refines = max(0, len(designs) - 1), max(0, len(good) - 1)
    if rebuilds or refines:
        title = f"Rebuilt x{rebuilds}" if rebuilds else f"Refine x{refines}"
        if rebuilds and refines:
            sub = f"refine x{refines}"
        elif rebuilds:
            failed = [s for s in solves if s.get("status") != "success"]
            sub = _short_error(failed[0]) if failed else "design failed"
        else:
            fids = []
            for s in good[1:]:
                f = s.get("fidelity") or "?"
                if f not in fids:
                    fids.append(f)
            sub = ", ".join(fids)[:15]
        boxes[2] = ("gray", title, sub)
    elif good:
        boxes[2] = ("gray", "No retry", "kept at once")
    boxes[3] = _outcome(design_dir, stages, limits)
    return boxes


def _events(run_dir):
    try:
        return (run_dir / "events.txt").read_text().splitlines()
    except OSError:
        return []


def _queued(lines):
    """design_id -> seconds into the run when it was queued for CAD creation."""
    out = {}
    for line in lines:
        m = re.match(r"^\[\s*([\d.]+)s\] queued (\S+) for CAD creation", line)
        if m and m.group(2) not in out:
            out[m.group(2)] = float(m.group(1))
    return out


def _end_bar(lines):
    """(title, subtitle) of the closing bar: what you typed and how the campaign ended, or None."""
    typed, over = None, None
    for line in lines:
        m = re.match(r"^\[\s*([\d.]+)s\] you: (.*)$", line)
        if m and typed is None:
            typed = (float(m.group(1)), m.group(2).strip())
        m = re.match(r"^\[\s*([\d.]+)s\] AuCaM: campaign over \(([^;)]*)", line)
        if m:
            over = (float(m.group(1)), m.group(2).strip())
    if typed is None and over is None:
        return None
    title = f"{typed[0]:.0f} s: you typed {typed[1][:34]}" if typed else f"{over[0]:.0f} s: campaign over"
    sub = f"AuCaM exit: {over[1]}" if over else "the run was still going"
    return title, sub[:64]


def _design_dirs(run_dir):
    return [p for p in run_dir.iterdir()
            if p.is_dir() and ((p / "job.json").exists() or (p / "result.json").exists() or (p / "stages").is_dir())]


def _label(design_id, bases):
    if len(bases) == 1:
        return "base" if design_id in bases else design_id.split("_")[-1]
    return design_id[:11]


def _box(x, y, colour, title, sub):
    fill, stroke, ink = COLORS[colour]
    cx = x + BOX_W // 2
    return (f'<rect x="{x}" y="{y}" width="{BOX_W}" height="{BOX_H}" rx="6" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="0.8"/>'
            f'<text x="{cx}" y="{y + 15}" text-anchor="middle" dominant-baseline="central" font-family="{FONT}" '
            f'font-size="14" font-weight="500" fill="{ink}">{escape(title)}</text>'
            f'<text x="{cx}" y="{y + 31}" text-anchor="middle" dominant-baseline="central" font-family="{FONT}" '
            f'font-size="12" fill="{stroke}">{escape(sub)}</text>')


def _text(x, y, s, size=12, weight=400, anchor="start", fill="#444441"):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" dominant-baseline="central" font-family="{FONT}" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}">{escape(s)}</text>')


def build_svg(run_dir):
    """The flowchart of the run in `run_dir` as an SVG string."""
    run_dir = pathlib.Path(run_dir)
    limits = _limits(run_dir)
    lines = _events(run_dir)
    queued = _queued(lines)
    dirs = _design_dirs(run_dir)
    dirs.sort(key=lambda p: (queued.get(p.name, 1e9), p.name))
    bases = [p.name for p in dirs if "_v" not in p.name]
    out = ['<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" '
           'orient="auto-start-reverse"><path d="M2 1L8 5L2 9" fill="none" stroke="#888780" stroke-width="1.5" '
           'stroke-linecap="round" stroke-linejoin="round"/></marker></defs>']
    for x, name in zip(X, HEADERS):
        out.append(_text(x + BOX_W // 2, 26, name, anchor="middle"))
    for i, d in enumerate(dirs):
        y = TOP + i * LANE_STEP
        out.append(_text(14, y + 14, _label(d.name, bases), 14, 500))
        t = queued.get(d.name)
        out.append(_text(14, y + 30, f"{t:.0f} s" if t is not None else "-"))
        prev = None
        for j, box in enumerate(_lane(d, limits)):
            if box is None:
                continue
            out.append(_box(X[j], y, *box))
            if prev is not None:
                out.append(f'<line x1="{X[prev] + BOX_W + 2}" y1="{y + 20}" x2="{X[j] - 2}" y2="{y + 20}" '
                           f'stroke="#888780" stroke-width="1.5" marker-end="url(#arrow)"/>')
            prev = j
    y = TOP + len(dirs) * LANE_STEP + 6
    bar = _end_bar(lines)
    if bar:
        out.append(f'<rect x="{X[0]}" y="{y}" width="{X[3] + BOX_W - X[0]}" height="{BOX_H}" rx="6" fill="{COLORS["gray"][0]}" '
                   f'stroke="{COLORS["gray"][1]}" stroke-width="0.8"/>')
        mid = (X[0] + X[3] + BOX_W) // 2
        out.append(_text(mid, y + 15, bar[0], 14, 500, "middle", COLORS["gray"][2]))
        out.append(_text(mid, y + 31, bar[1], 12, 400, "middle", COLORS["gray"][1]))
        y += BOX_H + 14
    lx = X[0]
    for colour, label in (("teal", "meets every limit"), ("amber", "near miss"), ("red", "failed or far off"),
                          ("gray", "step or no result")):
        fill, stroke, _ = COLORS[colour]
        out.append(f'<rect x="{lx}" y="{y + 8}" width="14" height="14" rx="3" fill="{fill}" stroke="{stroke}" '
                   f'stroke-width="0.8"/>')
        out.append(_text(lx + 20, y + 15, label))
        lx += 20 + len(label) * 7 + 24
    height = y + 40
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="680" height="{height}" viewBox="0 0 680 {height}" '
            f'role="img"><title>Flowchart of the run in {escape(run_dir.name)}</title>'
            f'<rect width="680" height="{height}" fill="#FFFFFF"/>' + "".join(out) + "</svg>")


def write_flowchart(run_dir, out=None):
    """Write <run_dir>/flowchart.svg (or `out`) and return its path."""
    path = pathlib.Path(out) if out else pathlib.Path(run_dir) / "flowchart.svg"
    path.write_text(build_svg(run_dir))
    return path


def latest_run_dir(base="runs/step9/jobs"):
    """The newest run folder under `base`: the folder with the most recently written events.txt, at most two
    levels down (<base>/<stamp>/<case>), or <base> itself for runs made before the stamp folders."""
    base = pathlib.Path(base)
    found = list(base.glob("*/*/events.txt")) + list(base.glob("events.txt"))
    if not found:
        raise FileNotFoundError(f"no run with an events.txt under {base}")
    return max(found, key=lambda p: p.stat().st_mtime).parent


def show(run_dir=None):
    """Notebook cell: draw the flowchart of a run (the newest when no folder is given) and save the SVG next to it."""
    from IPython.display import SVG, display
    run_dir = pathlib.Path(run_dir) if run_dir else latest_run_dir()
    print("run folder:", run_dir)
    display(SVG(data=build_svg(run_dir)))
    print("saved:", write_flowchart(run_dir))


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else latest_run_dir()
    print("wrote", write_flowchart(folder))
