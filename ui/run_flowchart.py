"""A flowchart of a run as one SVG file, laid out like the live view: one row per design, one box per step.

    python run_campaign.py ...                    writes <run folder>/flowchart.svg at the end of every run
    python -m ui.run_flowchart [RUN_FOLDER]       writes it for a finished run (default: the newest)
    from ui.run_flowchart import show; show()     in a notebook

The boxes and their colours come from board.py, so the picture and the page always agree. Hover over a box (when the SVG
is open in a browser) for its full text.
"""
import pathlib
import sys
import textwrap
from html import escape

from ui import board

LABEL_W, BOX_W, BOX_H, GAP, ROW_H, TOP = 200, 164, 80, 6, 92, 88
FONT = "Helvetica, Arial, sans-serif"
COLORS = {                                     # fill, stroke and small text, title
    "teal": ("#E1F5EE", "#0F6E56", "#085041"),
    "amber": ("#FAEEDA", "#854F0B", "#633806"),
    "red": ("#FCEBEB", "#A32D2D", "#791F1F"),
    "blue": ("#E6F1FB", "#185FA5", "#0C447C"),
    "purple": ("#EEEDFE", "#534AB7", "#3C3489"),
    "gray": ("#F1EFE8", "#5F5E5A", "#444441"),
}
LEGEND = (("teal", "worked / meets limits"), ("amber", "near miss"), ("red", "failed / far off"),
          ("blue", "running"), ("purple", "controller"), ("gray", "waiting / discarded"))


# ---------------- drawing ----------------
def _clean(s):
    """Text that is safe inside XML: solver errors can carry control characters."""
    return "".join(c if c >= " " else " " for c in str(s))


def _wrap(s, width, lines):
    return textwrap.wrap(_clean(s), width=width, max_lines=lines, placeholder="...")


def _text(x, y, s, size=12, weight=400, anchor="start", fill="#444441"):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" dominant-baseline="central" font-family="{FONT}" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}">{escape(_clean(s))}</text>')


def _rect(x, y, w, h, colour, stroke_w=0.8):
    fill, stroke, _ = COLORS[colour]
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{stroke_w}"/>')


def _box(x, y, tile):
    """One process: title, when it started, what it ran on, and up to two lines about it."""
    _, stroke, ink = COLORS[tile["color"]]
    res = tile.get("res")
    full = (f"{tile['title']}: {tile['sub']}" + (f" | started {tile['when']}" if tile.get("when") else "")
            + (f" | {res}" if res else ""))
    out = [f"<g><title>{escape(_clean(full))}</title>",
           _rect(x, y, BOX_W, BOX_H, tile["color"], 2.5 if tile.get("final") else 0.8),
           _text(x + 8, y + 14, (_wrap(tile["title"], 23, 1) or [""])[0], 13, 700, fill=ink)]
    line = y + 31
    if res:                       # a badge at the right of the time line: GPU filled, CPU outlined, cloud dashed
        w = 10 + 6 * len(res)
        left = x + BOX_W - 6 - w
        dash = ' stroke-dasharray="3 2"' if res == "cloud" else ""
        out.append(f'<rect x="{left}" y="{line - 7}" width="{w}" height="14" rx="3" '
                   f'fill="{"#2C2C2A" if res == "GPU" else "#FFFFFF"}" stroke="#2C2C2A" stroke-width="0.8"{dash}/>')
        out.append(_text(left + w / 2, line, res, 10, 700, "middle", "#FFFFFF" if res == "GPU" else "#2C2C2A"))
    if tile.get("when") or res:
        if tile.get("when"):
            out.append(_text(x + 8, line, tile["when"], 11, fill=stroke))
        line += 16
    for part in _wrap(tile["sub"], 25, 2):
        out.append(_text(x + 8, line, part, 12, fill=ink))
        line += 15
    out.append("</g>")
    return "".join(out)


def build_svg(run_dir):
    """The flowchart of the run in `run_dir` as an SVG string."""
    run_dir = pathlib.Path(run_dir)
    state = board.build_state(run_dir)
    rows, limits = state["rows"], state["limits"]
    longest = max((len(r["tiles"]) for r in rows), default=0)
    width = max(860, LABEL_W + longest * (BOX_W + GAP) + 14)
    out = [_text(14, 18, f"{len(rows)} designs, {state['meets']} meeting every limit, {state['clock']} s, "
                         f"controller ${state['usd']:.4f}", 14, 700)]
    if limits:
        out.append(_text(14, 38, f"Limits: deflection <= {limits['max_disp_mm']:g} mm, mass <= "
                                 f"{limits['max_mass_g']:g} g, safety factor >= {limits['min_safety_factor']:g}"))
    x = 14
    for colour, label in LEGEND:
        out.append(_rect(x, 54, 14, 14, colour))
        out.append(_text(x + 20, 61, label))
        x += 20 + len(label) * 6 + 22
    out.append(_text(14, 76, "Badge: what the step ran on (GPU, CPU, cloud).", 11, fill="#6F6E69"))
    for i, row in enumerate(rows):
        y = TOP + i * ROW_H
        out.append(f'<line x1="14" y1="{y - 6}" x2="{width - 14}" y2="{y - 6}" stroke="#E3E1D8" stroke-width="1"/>')
        out.append(_text(14, y + 14, row["id"], 14, 700))
        below = (_wrap(row["origin"], 30, 1) + _wrap(row["intent"], 30, 3))[:4]
        for k, part in enumerate(below):
            out.append(_text(14, y + 31 + 14 * k, part, 11, fill="#6F6E69"))
        for j, tile in enumerate(row["tiles"]):
            out.append(_box(LABEL_W + j * (BOX_W + GAP), y, tile))
    y = TOP + len(rows) * ROW_H
    if state["status"] == "over":
        out.append(_rect(14, y, 520, 40, "gray"))
        out.append(_text(274, y + 14, f"{state['clock']} s: over", 13, 700, "middle", COLORS["gray"][2]))
        out.append(_text(274, y + 29, state["end"][:80], 12, 400, "middle", COLORS["gray"][1]))
        y += 48
    height = y + 8
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img"><title>Flowchart of the run in {escape(run_dir.name)}</title>'
            f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>' + "".join(out) + "</svg>")


def write_flowchart(run_dir, out=None):
    """Write <run_dir>/flowchart.svg (or `out`) and return its path."""
    path = pathlib.Path(out) if out else pathlib.Path(run_dir) / "flowchart.svg"
    path.write_text(build_svg(run_dir))
    return path


def latest_run_dir(base="runs"):
    """The newest round's folder under `base`."""
    found = board.newest_run(base)
    if found is None:
        raise FileNotFoundError(f"no run under {base}")
    return board.round_of(board.session_of(found))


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
