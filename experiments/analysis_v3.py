"""Tables, plots and the Inventor export of run_experiments_v3_1.ipynb. No model calls and no runs.

    cad-env/bin/python experiments/analysis_v3.py o1a | o1b | o2a | o2b
    cad-env/bin/python experiments/analysis_v3.py o3 [-n 5]

Everything is read from runs/experiment_v3_1/. Tables go to its report/, plots to report/graphics/, and the
Inventor folders, with the table to fill in (o3_table.csv), to its inventor/.

O1: the o1a results are a LaTeX table (o1a_table.tex) and one plot of how close the assumed values are. In the table
and the O1b bars each part counts equally: a part's runs are averaged first, then the parts, and the spread shown is
the standard error over the parts. In O1b a run without a valid design scores 0.

A VALID design: solved, not discarded, the true material, meets the true mass, deflection (scaled to the true load)
and safety factor, fits the true envelope; a script made twice counts once.
MANUAL CHECK: the checks above do not look at mounting holes, pin size or where the load acts. Runs that got those wrong
were found by hand and are listed in experiments/interface_rejects.csv; none of their designs counts as valid. The list
belongs to the runs as they are now: check it again after any rerun.
SCORE (higher is better): w_mass * (1 - mass / limit) + (1 - w_mass) * (1 - deflection / limit), with
w_mass = 0.7 when the true priority is mass and 0.3 when it is stiffness.
COST: cloud dollars + GPU electricity + CPU electricity.
  gpu_h        time at least one local model call was running, from trace.jsonl (overlaps count once); priced
  gpu_claim_h  what AuCaM charged: GPU slots a launch held x its run time; reported, not priced
  cpu_h        what AuCaM charged: threads a launch held x its run time; priced
"""
import argparse
import csv
import datetime
import json
import math
import os
import pathlib
import re
import shutil
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
import numpy as np                                                 # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import truth as T                                                  # noqa: E402
from core.loading import MATERIALS                                 # noqa: E402
from stages.prepare import LOAD_PATCH_RADIUS_MM                    # noqa: E402

OUT = REPO / "runs" / os.environ.get("EXPERIMENT", "experiment_v3_1")
REPORT = OUT / "report"
FIGURES = REPO / "report" / "graphics"      # the plots go straight into the report
O1B_TITLE = "Experiment 1b: Effect of Clarifying Questions on Designs"

# ---- numbers you may want to change ----
W_PRIORITY = 0.7            # score weight of the true priority; the other objective gets the rest
CPU_W_PER_CORE = 6.0        # ASSUMED watts of one busy CPU thread: loaded package power / 24 threads
FIT_MM = 0.1                # envelope tolerance, as agents/cad_review.py
NEAR = 0.20                 # a result this close to a limit is flagged, as refine_margin in controller/base.py
ERROR_RANGE = (-100, 450)   # O1a error plot: the main range of the x axis; values outside get ranges of their own
REFERENCE_SD = 10.0         # O1a error plot: standard deviation (%) of the Gaussian reference, centered at 0
MIN_BANDWIDTH = 5.0         # O1a error plot: narrowest kernel (%), so many exact values do not make a spike
SPLIT_PAD = 50.0            # O1a error plot: % shown on each side of a group of values off the main range
O2B_KEPT = 3            # designs of the one-round run that are round 1 of the 2-round arm (round2_from.py)
_power = json.loads((REPO / "settings/llm_config.json").read_text())["local_power"]
GPU_KW = (_power["gpu_watts"] + _power["host_watts"]) / 1000
USD_PER_KWH = _power["usd_per_kwh"]

TRUTH = T.load_truth()
FIELDS = T.SCORED
NUMERIC = ["envelope", "load", "max_disp_mm", "max_mass_g", "min_safety_factor"]
LEVELS = ["full", "partial", "vague"]
MODES = ["static", "rules", "mixed", "llm"]
COLORS = {"static": "#7f7f7f", "rules": "#0072B2", "mixed": "#E69F00", "llm": "#009E73"}


# ================= small helpers =================
def read(path):
    return json.loads(pathlib.Path(path).read_text())


def ledger(folder):
    """The rows of a run's ledger.csv (campaign/books.py): one per stage launch and per kind of model call."""
    path = folder / "ledger.csv"
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def local_calls(folder):
    """((round, stage, design, launch), hours) of every local model call of a run, from trace.jsonl. Calls running at
    the same time split that time between them, so the hours of a run add up to the time at least one was running."""
    path = folder / "trace.jsonl"
    if not path.exists():
        return []
    keys, edges = [], []                    # edges: (time, 1 start or 0 end, call number)
    with open(path, encoding="utf-8") as f:
        for text in f:
            line = json.loads(text)
            if line["kind"] == "llm_call" and line.get("placement") == "local":
                if line["seconds"] > 0:
                    end = datetime.datetime.fromisoformat(line["ts"]).timestamp()  # the line is written at the end
                    edges += [(end - line["seconds"], 1, len(keys)), (end, 0, len(keys))]
                keys.append(tuple(str(line.get(k, "")) for k in ("round", "stage", "design_id", "launch_no")))
    hours, running, before = [0.0] * len(keys), set(), 0.0
    for at, starts, call in sorted(edges):
        for other in running:
            hours[other] += (at - before) / len(running) / 3600
        before = at
        if starts:
            running.add(call)
        else:
            running.remove(call)
    return list(zip(keys, hours))


def finished(pattern):
    """Run folders under the experiment folder that match and have finished."""
    folders = [p.parent for p in sorted(OUT.glob(pattern + "/done"))]
    commits = {(f / "commit.txt").read_text() for f in folders if (f / "commit.txt").exists()}
    if len(commits) > 1 or any("uncommitted" in c for c in commits):
        print(f"WARNING: these runs were not all made from one committed version: {sorted(commits)}")
    return folders


def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def by_part(pairs):
    """(mean, standard error) over parts of (part, value) pairs. A part's runs are averaged first, so every part
    has the same weight however many runs it has."""
    parts = {}
    for part, value in pairs:
        parts.setdefault(part, []).append(value)
    means = [sum(v) / len(v) for v in parts.values()]
    spread = statistics.stdev(means) / math.sqrt(len(means)) if len(means) > 1 else 0.0
    return sum(means) / len(means), spread


def median(values):
    values = sorted(values)
    if not values:
        return None
    mid = len(values) // 2
    return round(values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2, 2)


def table(name, rows, show=True):
    """Save rows as report/<name>.csv; show: also print them."""
    if not rows:
        print(f"{name}: no rows")
        return
    REPORT.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with open(REPORT / f"{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{name}.csv  ({len(rows)} rows)")
    if show:
        text = [["" if row.get(c) is None else str(row.get(c, "")) for c in columns] for row in rows]
        widths = [max(len(c), *(len(line[i]) for line in text)) for i, c in enumerate(columns)]
        for line in [columns, *text]:
            print("  ".join(v.ljust(w) for v, w in zip(line, widths)))


def save(figure, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(figure)
    print(f"PLOT {FIGURES / name}")


# ================= O1a: filling in the blanks =================
def values_of(criteria):
    return {k: x["value"] for k, x in criteria.items() if isinstance(x, dict)}


def sizes(values):
    return sorted(hi - lo for lo, hi in values["envelope"].values())


def is_right(field, values, truth):
    """The same tolerances as results.fields_right."""
    if field == "envelope":
        return all(abs(a - b) <= 0.05 * b for a, b in zip(sizes(values), sorted(truth["envelope_mm"])))
    if field == "load":
        return abs(math.hypot(*values["load"]) - truth["load_n"]) <= 0.05 * truth["load_n"]
    if field == "material":
        return values["material"] == truth["material"]
    if field == "priorities":
        return max(values["priorities"], key=values["priorities"].get) == truth["priority"]
    return math.isclose(values[field], truth[field], rel_tol=0.01)

def percent_errors(field, values, truth):
    """Signed % errors of a numeric value; three for the envelope (smallest side first). [] for the others."""
    if field == "envelope":
        return [100 * (a - b) / b for a, b in zip(sizes(values), sorted(truth["envelope_mm"]))]
    if field == "load":
        return [100 * (math.hypot(*values["load"]) - truth["load_n"]) / truth["load_n"]]
    if field in NUMERIC:
        return [100 * (values[field] - truth[field]) / truth[field]]
    return []

def shown(field, values):
    if field == "envelope":
        return " x ".join(f"{s:g}" for s in sizes(values))
    if field == "load":
        return f"{math.hypot(*values['load']):.4g} N"
    if field == "priorities":
        return max(values["priorities"], key=values["priorities"].get)
    return values[field]

def density(values, grid):
    """Gaussian kernel density of values on grid. Silverman's bandwidth, robust to a few very large errors."""
    q1, q3 = np.percentile(values, [25, 75])
    spread = min(np.std(values, ddof=1), (q3 - q1) / 1.349) or np.std(values, ddof=1)
    width = max(0.9 * spread * len(values) ** -0.2, MIN_BANDWIDTH)
    return gaussian(grid[:, None], values, width).mean(axis=1)


def gaussian(x, center, sd):
    return np.exp(-0.5 * ((x - center) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))


def score_intakes():
    """One row per run and field of the o1a runs under OUT, scored against the true values."""
    rows = []
    for folder in finished("o1a/*"):
        case, repeat = folder.name.rsplit(".", 1)
        part, level = case.split(".")
        intake = read(folder / "intake.json")
        if intake["status"] != "ok" or "first_criteria" not in intake:
            print(f"{folder.name}: not scored ({intake['status']})")
            continue
        truth, first = TRUTH[part], intake["first_criteria"]
        before, after = values_of(first), values_of(intake["criteria"])
        asked_file = folder / "answers.fields.json"
        asked = read(asked_file) if asked_file.exists() else []
        for field in FIELDS:
            source = first[field]["source"]
            was, now = is_right(field, before, truth), is_right(field, after, truth)
            outcome = ("right both" if was and now else "recovered" if now else "lost" if was
                       else "wrong, asked" if field in asked else "wrong, not asked")
            found = percent_errors(field, before, truth) if source == "assumed" else []
            rows.append({"case": case, "repeat": repeat, "level": level, "field": field, "source": source,
                         "value_before": shown(field, before), "value_after": shown(field, after),
                         "right_before": int(was), "right_after": int(now), "asked": int(field in asked),
                         "outcome": outcome, "error_pct": "; ".join(f"{e:+.1f}" for e in found)})
    return rows


def o1a():
    rows = score_intakes()
    for r in rows:
        r.update({k: int(r[k]) for k in ("right_before", "right_after", "asked")})
    errors = [(r["field"], r["level"], float(e)) for r in rows for e in r["error_pct"].split("; ") if e]
    runs = [{"case": case, "level": level,
             "questions": sum(r["asked"] for r in rows if (r["case"], r["repeat"]) == (case, repeat))}
            for case, repeat, level in sorted({(r["case"], r["repeat"], r["level"]) for r in rows})]
    table("o1a_fields", rows, show=False)
    levels = [v for v in LEVELS if any(r["level"] == v for r in rows)]
    if not levels:
        return

    summary = []
    for level in levels:
        here = [r for r in rows if r["level"] == level]
        n = sum(r["level"] == level for r in runs)
        stated = [r for r in here if r["source"] == "stated"]
        assumed = [r for r in here if r["source"] == "assumed"]
        sizes_of_error = [abs(e) for _, v, e in errors if v == level]
        text_fields = [r for r in assumed if r["field"] not in NUMERIC]
        summary.append({
            "level": level, "runs": n,
            "stated_per_run": round(len(stated) / n, 2), "assumed_per_run": round(len(assumed) / n, 2),
            "stated_but_wrong": sum(not r["right_before"] for r in stated),
            "median_abs_error_pct": median(sizes_of_error),
            "share_within_10pct": mean([int(e <= 10) for e in sizes_of_error]),
            "material_priority_match": mean([r["right_before"] for r in text_fields]),
            "questions_per_run": mean([r["questions"] for r in runs if r["level"] == level]),
            "right_before_per_run": round(sum(r["right_before"] for r in here) / n, 2),
            "right_after_per_run": round(sum(r["right_after"] for r in here) / n, 2),
            "recovered": sum(r["outcome"] == "recovered" for r in here),
            "lost": sum(r["outcome"] == "lost" for r in here),
            "wrong_asked": sum(r["outcome"] == "wrong, asked" for r in here),
            "wrong_not_asked": sum(r["outcome"] == "wrong, not asked" for r in here)})
    table("o1a_summary", summary)

    # per run: [stated right, assumed right, stated wrong, assumed wrong]
    counts = {level: {} for level in levels}
    for r in rows:
        run = counts[r["level"]].setdefault((r["case"], r["repeat"]), [0, 0, 0, 0])
        run[(0 if r["right_before"] else 2) + (0 if r["source"] == "stated" else 1)] += 1

    def over_parts(level, value):
        return by_part((case.split(".")[0], value(run)) for (case, _), run in counts[level].items())

    # the report's table: fields per run (of 7) by level of detail
    lines = [r"\begin{tabular}{lcccccc}", r"  \toprule",
             r"   & \multicolumn{2}{c}{\textbf{Right}} & \multicolumn{2}{c}{\textbf{Wrong}} & "
             r"\multicolumn{2}{c}{\textbf{Right in total}} \\",
             r"  \cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
             r"  \textbf{Description} & \textbf{Stated} & \textbf{Assumed} & \textbf{Stated} & \textbf{Assumed} & "
             r"\textbf{Before} & \textbf{After} \\",
             r"  \midrule"]
    for level in levels:
        cells = [level.capitalize()] + [f"{over_parts(level, lambda run: run[i])[0]:.1f}" for i in range(4)]
        after = {}                          # fields right after the questions, in each run
        for r in rows:
            if r["level"] == level:
                key = (r["case"], r["repeat"])
                after[key] = after.get(key, 0) + r["right_after"]
        for middle, spread in (over_parts(level, lambda run: run[0] + run[1]),
                               by_part((case.split(".")[0], n) for (case, _), n in after.items())):
            cells.append(rf"{middle:.1f} $\pm$ {spread:.1f}")
        lines.append("  " + " & ".join(cells) + r" \\")
    lines += [r"  \bottomrule", r"\end{tabular}"]
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "o1a_table.tex").write_text("\n".join(lines) + "\n")
    print(f"TABLE {REPORT / 'o1a_table.tex'}")

    error_plot(errors)


def error_segments(values):
    """The x ranges of the split axis: ERROR_RANGE, plus a narrow range around each group of values outside it.
    Each is (low, high, the values it holds, or None for the main range)."""
    lo, hi = ERROR_RANGE
    groups = []
    for v in sorted(values):
        if lo <= v <= hi:
            continue
        if groups and v - groups[-1][-1] <= 2 * SPLIT_PAD and (v < lo) == (groups[-1][-1] < lo):
            groups[-1].append(v)
        else:
            groups.append([v])
    below = [(g[0] - SPLIT_PAD, min(g[-1] + SPLIT_PAD, lo), g) for g in groups if g[0] < lo]
    above = [(max(g[0] - SPLIT_PAD, hi), g[-1] + SPLIT_PAD, g) for g in groups if g[0] > hi]
    return below + [(lo, hi, None)] + above


def error_plot(errors):
    """How close the assumed values are: one density of the signed % errors per level, overlaid, and a Gaussian.
    The x axis is split, so that only the ranges with values take room."""
    segments = error_segments([e for _, _, e in errors])
    widths = [6 if held is None else 1 for _, _, held in segments]
    figure, axes = plt.subplots(1, len(segments), figsize=(7 + 0.7 * (len(segments) - 1), 4.5), sharey=True,
                                squeeze=False, gridspec_kw={"width_ratios": widths, "wspace": 0.08})
    axes = list(axes[0])
    peak = 0.0                          # highest point of the data curves
    for ax, (low, high, held) in zip(axes, segments):
        grid = np.linspace(low, high, 1201)
        ax.plot(grid, gaussian(grid, 0.0, REFERENCE_SD), color="black", linestyle="--",
                label=f"Gaussian reference (SD {REFERENCE_SD:g}%)")
        for level, color in zip(LEVELS, ("#0072B2", "#E69F00", "#009E73")):
            values = np.array([e for _, v, e in errors if v == level])
            if len(values) < 2:             # no curve from fewer than two values
                continue
            curve = density(values, grid)
            peak = max(peak, curve.max())
            ax.plot(grid, curve, color=color, label=level)
            ax.fill_between(grid, curve, color=color, alpha=0.2)
        ax.set_xlim(low, high)
        if held is not None:                # one tick, so that the labels of a narrow range do not run together
            first, last = round(held[0]), round(held[-1])
            ax.set_xticks([(held[0] + held[-1]) / 2], [f"{first}" if first == last else f"{first} to\n{last}"])
    axes[0].set_ylim(0, peak + 0.0025 if peak else None)         # shared by every range
    axes[0].set_ylabel("density")
    main = next(ax for ax, segment in zip(axes, segments) if segment[2] is None)
    main.legend()

    mark = {"marker": [(-1, -2), (1, 2)], "markersize": 9, "linestyle": "none", "color": "black",
            "markeredgecolor": "black", "markeredgewidth": 1, "clip_on": False}
    for left, right in zip(axes, axes[1:]):         # the break marks
        left.spines["right"].set_visible(False)
        right.spines["left"].set_visible(False)
        right.tick_params(axis="y", which="both", left=False)
        left.plot([1, 1], [0, 1], transform=left.transAxes, **mark)
        right.plot([0, 0], [0, 1], transform=right.transAxes, **mark)

    figure.suptitle("Experiment 1a: How Close Assumed Values Are")
    figure.supxlabel("error of the assumed value (%)", fontsize=10)
    save(figure, "o1_2_error.png")


# ================= campaign runs =================
def fits(step, envelope):
    """Whether the part fits the envelope, sides compared smallest to smallest."""
    import cadquery as cq
    box = cq.importers.importStep(str(step)).val().BoundingBox()
    return all(a <= b + FIT_MM for a, b in zip(sorted((box.xlen, box.ylen, box.zlen)), sorted(envelope)))


def rejected_runs():
    """The runs listed in interface_rejects.csv, as "experiment/section/run"."""
    with open(REPO / "experiments/interface_rejects.csv", newline="") as f:
        return {row["run"] for row in csv.DictReader(f)}


def valid_designs(folder, truth, only=None, seen=None):
    """The valid designs of one campaign, judged by the true values of its part. only: the design ids to look at.
    seen: scripts already counted, and added to. A design that was discarded, or that is close to a limit with no
    finer solve to confirm it, does not count."""
    if "/".join(folder.parts[-3:]) in rejected_runs():       # wrong mounting or load position
        return []
    session = read(folder / "session.json")
    known = {d["design"]: (r["criteria"], bool(d.get("discarded") or d.get("unconfirmed")))
             for r in session["rounds"] for d in r["designs"]}
    out, seen = [], set() if seen is None else seen
    for path in sorted(folder.rglob("result.json")):
        r = read(path)
        if r["status"] != "success" or r["design_id"] not in known or (only is not None and r["design_id"] not in only):
            continue
        criteria, left_out = known[r["design_id"]]
        if left_out:
            continue
        v = values_of(criteria)
        if v["material"] != truth["material"]:
            continue
        scale = truth["load_n"] / math.hypot(*v["load"])             # linear analysis: results scale with the load
        m = r["metrics"]
        mass, disp, safety = m["mass_g"], m["max_disp_mm"] * scale, m["safety_factor"] / scale
        if not (mass <= truth["max_mass_g"] and disp <= truth["max_disp_mm"]
                and safety >= truth["min_safety_factor"]):
            continue
        step = pathlib.Path(r["step_path"])
        step = step if step.is_absolute() else REPO / step
        script = step.with_suffix(".py")
        key = script.read_text() if script.exists() else str(step)
        if key in seen or not fits(step, truth["envelope_mm"]):
            continue
        seen.add(key)
        w_mass = W_PRIORITY if truth["priority"] == "mass" else 1 - W_PRIORITY
        score = w_mass * (1 - mass / truth["max_mass_g"]) + (1 - w_mass) * (1 - disp / truth["max_disp_mm"])
        near = any(abs(value / limit - 1) <= NEAR for value, limit in
                   ((mass, truth["max_mass_g"]), (disp, truth["max_disp_mm"]),
                    (safety, truth["min_safety_factor"])))
        out.append({"design": r["design_id"], "score": score, "near_limit": int(near), "step": step, "result": r,
                    "criteria": v})
    return out


def cost(rows, calls):
    """Dollars and hours of some ledger rows and local model calls."""
    cloud = sum(float(r["usd"] or 0) for r in rows)
    gpu_h = sum(hours for _, hours in calls)
    claim_h = sum(float(r["gpu_hours"] or 0) for r in rows)
    cpu_h = sum(float(r["cpu_hours"] or 0) for r in rows)
    gpu = gpu_h * GPU_KW * USD_PER_KWH
    cpu = cpu_h * CPU_W_PER_CORE / 1000 * USD_PER_KWH
    return {"usd_cloud": round(cloud, 5), "usd_gpu": round(gpu, 5), "usd_cpu": round(cpu, 5),
            "usd_total": round(cloud + gpu + cpu, 5),
            "gpu_h": round(gpu_h, 4), "gpu_claim_h": round(claim_h, 4), "cpu_h": round(cpu_h, 4)}


def campaign_row(folder, part, plan_folder=None):
    """Everything measured on one campaign run. plan_folder: the run of a plan it started from."""
    own, own_calls = ledger(folder), local_calls(folder)
    rows = (ledger(plan_folder) if plan_folder else []) + own
    calls = (local_calls(plan_folder) if plan_folder else []) + own_calls
    good = valid_designs(folder, TRUTH[part])
    good_ids = {d["design"] for d in good}
    spent = cost(rows, calls)
    session = read(folder / "session.json")
    solves = [r for r in own if r["stage"] == "solve"]                  # in the order they finished
    first = next((i for i, r in enumerate(solves, 1)
                  if r["status"] == "success" and r["design_id"] in good_ids), None)
    bad = [r for r in own if r["stage"] in ("design", "setup", "solve") and r["status"] != "success"]
    bad_keys = {(r["round"], r["stage"], r["design_id"], r["launch_no"]) for r in bad}
    wasted = cost(bad, [c for c in own_calls if c[0] in bad_keys])
    control = [r for r in own if r["stage"] == "controller"]
    results = [read(p) for p in folder.rglob("result.json")]
    statuses = [r["status"] for r in results]
    best = max(good, key=lambda d: d["score"], default=None)
    return {"valid": len(good), "any_valid": int(bool(good)),
            "best_score": round(best["score"], 4) if best else None,
            "best_near_limit": best["near_limit"] if best else None,
            **spent,
            "usd_per_valid": round(spent["usd_total"] / len(good), 5) if good else None,
            "designs": len(statuses), "solved": statuses.count("success"), "solves_to_first": first,
            "unconfirmed": sum(r.get("reason") == "unconfirmed" for r in results),
            "wasted_share": round(wasted["usd_total"] / spent["usd_total"], 3) if spent["usd_total"] else None,
            "ctrl_calls": sum(int(r["model_calls"] or 0) for r in control),
            "ctrl_usd": round(sum(float(r["usd"] or 0) for r in control), 5),
            "rounds": len(session["rounds"]), "end_reason": session["end_reason"],
            "minutes": round(int((folder / "done").read_text()) / 60, 1)}


def o2a_rows():
    rows = []
    for folder in finished("o2a/*"):
        part, mode, repeat = folder.name.split(".")
        plan = OUT / "o2a_plans" / f"{part}.{repeat}"                  # every mode pays for the shared plan
        rows.append({"case": part, "mode": mode, "repeat": repeat, **campaign_row(folder, part, plan)})
    return rows


def group_summary(rows, key, order):
    out = []
    for name in order:
        here = [r for r in rows if r[key] == name]
        if not here:
            continue
        valid = sum(r["valid"] for r in here)
        out.append({key: name, "runs": len(here), "runs_with_valid": sum(r["any_valid"] for r in here),
                    "valid_per_run": mean([r["valid"] for r in here]),
                    "best_score": mean([r["best_score"] for r in here]),
                    **{k: mean([r[k] for r in here]) for k in ("usd_cloud", "usd_gpu", "usd_cpu", "usd_total")},
                    "usd_per_valid": round(sum(r["usd_total"] for r in here) / valid, 5) if valid else None,
                    **{k: mean([r[k] for r in here]) for k in
                       ("gpu_h", "gpu_claim_h", "cpu_h", "minutes", "unconfirmed", "solves_to_first", "wasted_share",
                        "ctrl_usd", "rounds")}})
    return out


def o2a():
    rows = o2a_rows()
    table("o2a_runs", rows, show=False)
    summary = group_summary(rows, "mode", MODES)
    for line in summary:                    # the plotted score: a run without a valid design counts 0
        line["best_score_by_part"] = round(by_part((r["case"], r["best_score"] or 0) for r in rows
                                                   if r["mode"] == line["mode"])[0], 4)
    table("o2a_summary", summary)
    if not rows:
        return

    # cost against best score and against valid designs: dots are runs, hollow diamonds are means. Every run is shown
    # and counted in the means; a run without a valid design sits at 0
    # third panel: the number of runs with a valid design, which the means in the first two do not show
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.5), gridspec_kw={"width_ratios": [3, 3, 2]})
    for ax, key, label in ((axes[0], "best_score", "best score"), (axes[1], "valid", "valid designs per run")):
        for mode in MODES:
            here = [r for r in rows if r["mode"] == mode]
            if not here:
                continue
            for r in here:
                ax.scatter(r["usd_total"], r[key] or 0, s=26, color=COLORS[mode])
            cost_mean = by_part((r["case"], r["usd_total"]) for r in here)[0]
            value = by_part((r["case"], r[key] or 0) for r in here)[0]
            ax.scatter(cost_mean, value, s=120, marker="D", facecolors="none", edgecolors=COLORS[mode], linewidths=2,
                       label=f"{mode} mean")
        ax.set_xlim(left=0)
        ax.margins(y=0.08)                                                  # room for the markers at 0
        ax.set_xlabel("cost per run ($)")
        ax.set_ylabel(label)
    shown_modes = [m for m in MODES if any(r["mode"] == m for r in rows)]
    totals = [sum(r["mode"] == m for r in rows) for m in shown_modes]
    good = [sum(r["any_valid"] for r in rows if r["mode"] == m) for m in shown_modes]
    bars = axes[2].bar(shown_modes, good, color=[COLORS[m] for m in shown_modes])
    axes[2].bar_label(bars, labels=[f"{g} of {n}" for g, n in zip(good, totals)])
    axes[2].set_ylim(0, 1.1 * max(totals))
    axes[2].set_ylabel("runs with a valid design")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8)
    figure.suptitle("Experiment 2a: Closed-Loop Correction and LLM Steering")
    figure.tight_layout(rect=(0, 0, 1, 0.97))              # after the title, leaving a gap under it
    save(figure, "o2_steering_modes.png")


def o2b():
    rows = []
    for folder in finished("o2b_feedback/*"):
        source = OUT / "o2b_one_round" / folder.name
        if not (source / "done").exists():
            continue
        part, repeat = folder.name.split(".")
        # 2 rounds: the first designs of the one-round run, then the round planned from them (round2_from.py)
        first = {job["design_id"] for job in read(source / "plan.json")["jobs"][:O2B_KEPT]}
        seen = set()                        # a script counts once in the run
        two = (valid_designs(source, TRUTH[part], only=first, seen=seen)
               + valid_designs(folder, TRUTH[part], seen=seen))
        for arm, good in (("2 rounds", two), ("one round", valid_designs(source, TRUTH[part]))):
            rows.append({"case": part, "repeat": repeat, "arm": arm, "valid": len(good), "any_valid": int(bool(good)),
                         "best_score": round(max(d["score"] for d in good), 4) if good else None})
    rows.sort(key=lambda r: (int(r["case"][4:]), r["repeat"], r["arm"]))
    table("o2b_runs", rows, show=False)
    summary = []
    for arm in ("2 rounds", "one round"):
        here = [r for r in rows if r["arm"] == arm]
        if here:
            summary.append({"arm": arm, "runs": len(here), "runs_with_valid": sum(r["any_valid"] for r in here),
                            "valid_per_run": mean([r["valid"] for r in here]),
                            "best_score": mean([r["best_score"] for r in here])})
    table("o2b_summary", summary)
    if not rows:
        return
    cases = sorted({r["case"] for r in rows})
    # one box per arm, one round on the left: a value per part (its repeats averaged first; no valid design counts 0).
    # The plot keeps its size however many runs there are
    figure, axes = plt.subplots(1, 2, figsize=(7, 4))
    for ax, (key, title) in zip(axes, [("valid", "valid designs"), ("best_score", "best score")]):
        values = [[by_part((c, r[key] or 0) for r in rows if (r["case"], r["arm"]) == (c, arm))[0] for c in cases]
                  for arm in ("one round", "2 rounds")]
        boxes = ax.boxplot(values, widths=0.45, patch_artist=True, medianprops={"color": "black"})
        for box, color in zip(boxes["boxes"], ("#C0C0C0", "#9ECAE9")):
            box.set_facecolor(color)
        ax.set_ylim(*((0, 6) if key == "valid" else (0, 1)))        # fixed scales
        ax.set_xticks([1, 2], ["1 round", "2 rounds"])
        ax.set_title(title)
    figure.suptitle("Experiment 2b: Single Batch Against Feedback Rounds", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    save(figure, "o2b_rounds_vs_batch.png")


def o1b():
    rows = []
    for folder in finished("o1b/*"):
        part, level, arm, repeat = folder.name.split(".")
        # full.stated is the reference: everything stated, nothing to ask. It starts from the O2a plan and pays for it
        plan = OUT / "o2a_plans" / f"{part}.{repeat}" if level == "full" else None
        rows.append({"case": part, "level": level, "arm": arm, "repeat": repeat, "path": folder,
                     **campaign_row(folder, part, plan)})
    for r in rows:
        r["group"] = f"{r['level']} {r['arm']}"
    order = ["full stated", "partial inactive", "partial active", "vague inactive", "vague active"]
    listed = rejected_runs()
    found = sum("/".join(r.pop("path").parts[-3:]) in listed for r in rows)
    table("o1b_runs", rows, show=False)
    print(f"{found} runs rejected by the manual interface check (experiments/interface_rejects.csv)")
    summary = group_summary(rows, "group", order)
    for line in summary:                    # the plotted score: failed runs count 0, parts weigh the same
        line["best_score_by_part"] = round(by_part((r["case"], r["best_score"] or 0) for r in rows
                                                   if r["group"] == line["group"])[0], 4)
    table("o1b_summary", summary)

    paired = []
    for case, level, repeat in sorted({(r["case"], r["level"], r["repeat"]) for r in rows if r["level"] != "full"}):
        arms = {r["arm"]: r for r in rows if (r["case"], r["level"], r["repeat"]) == (case, level, repeat)}
        if {"inactive", "active"} <= set(arms):
            off, on = arms["inactive"], arms["active"]
            paired.append({"case": case, "level": level, "repeat": repeat,
                           "valid_inactive": off["valid"], "valid_active": on["valid"],
                           "score_inactive": off["best_score"], "score_active": on["best_score"],
                           "usd_inactive": off["usd_total"], "usd_active": on["usd_total"]})
    table("o1b_paired", paired)

    groups = [g for g in order if any(r["group"] == g for r in rows)]
    if not groups:
        return
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, key, title in ((axes[0], "valid", "valid designs per run"), (axes[1], "best_score", "best score")):
        for i, group in enumerate(groups):
            here = [(r["case"], r[key] or 0) for r in rows if r["group"] == group]     # no valid design: score 0
            color = "#009E73" if group.endswith(" active") else "#999999" if group.endswith("inactive") else "#0072B2"
            height, error = by_part(here)
            ax.bar(i, height, color=color, alpha=0.6, yerr=error, capsize=4)
        ax.set_ylim(bottom=0)                                   # neither measure can be negative
        ax.set_xticks(range(len(groups)), groups, rotation=25, ha="right")
        ax.set_title(title)
    figure.suptitle(O1B_TITLE)
    save(figure, "o1b_v3.png")
    change_table(rows)


def change_table(rows):
    """O1b: each part's change in best score with the questions, then the mean change with its 95% interval."""
    t95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,       # two-sided t, by degrees of freedom
           6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
           15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
           23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045}     # (up to 30 parts)
    parts = sorted({r["case"] for r in rows}, key=lambda p: int(re.search(r"\d+", p).group()))    # 2 before 10
    out = []
    for level in ("partial", "vague"):
        changes = []
        for part in parts:
            score = {}
            for arm in ("inactive", "active"):
                here = [r["best_score"] or 0 for r in rows if (r["case"], r["level"], r["arm"]) == (part, level, arm)]
                if here:                                            # no valid design: score 0
                    score[arm] = sum(here) / len(here)
            if len(score) < 2:
                continue
            change = score["active"] - score["inactive"]
            changes.append(change)
            out.append({"level": level, "part": part, "change": round(change, 4)})
        if len(changes) < 2:
            continue
        middle = sum(changes) / len(changes)
        half = t95[len(changes) - 1] * statistics.stdev(changes) / math.sqrt(len(changes))
        out.append({"level": level, "part": "mean", "change": round(middle, 4),
                    "low": round(middle - half, 4), "high": round(middle + half, 4)})
    table("o1b_change", out)


# ================= O3: check in Inventor =================
def sim_record(folder, step, result):
    """The simulation record behind a result: same STEP file, same deflection."""
    for path in folder.rglob("sim_record.json"):
        record = read(path)
        if (record["status"] == "success" and pathlib.Path(record["inputs"]["step_path"]).name == step.name
                and pathlib.Path(record["inputs"]["step_path"]).resolve() == step.resolve()
                and record["metrics"]["max_disp_mm"] == result["metrics"]["max_disp_mm"]):
            return record
    return None


def face_lines(record, numbers):
    faces = {f["face"]: f for f in record["faces"]}
    return "\n".join(f"| {n} | {faces[n]['type']} | {faces[n]['center_mm']} | {faces[n]['extent_mm']} | "
                     f"{faces[n]['area_mm2']} |" for n in numbers)


def face_list(record, numbers):
    faces = {f["face"]: f for f in record["faces"]}
    return "; ".join(f"{n} {faces[n]['type']} at {faces[n]['center_mm']}" for n in numbers)


def material_of(record):
    """(name, properties) of the material the run solved with."""
    material = record["inputs"]["material"]
    return material, MATERIALS[material] if isinstance(material, str) else material


def held_directions(record):
    return ", ".join("XYZ"[d - 1] for d in record["inputs"]["support_dofs"])


def patch_position(record):
    """Where the load patch is when only part of the load faces is loaded (as stages/prepare.py), else None."""
    inputs, faces = record["inputs"], {f["face"]: f for f in record["faces"]}
    point = inputs.get("load_point")
    if not point or not all(faces[n]["type"] == "Plane" for n in inputs["load_faces"]):
        return None
    return ", ".join(f"{a} = {v:g}" for a, v in zip("xyz", point) if v is not None)


def instructions(name, record):
    inputs = record["inputs"]
    material, props = material_of(record)
    fx, fy, fz = inputs["load_force_n"]
    held = held_directions(record)
    radius = inputs["singular_radius_mm"]
    where = patch_position(record)
    patch = ""
    if where:
        patch = (f"\nThe force acts only on the part of these faces within {LOAD_PATCH_RADIUS_MM:g} mm of "
                 f"{where} (mm). Split the face with a circle of that radius and load the inside of it. The pipeline "
                 f"loaded {record['inp']['load_area_mm2']:.1f} mm2, centered at {record['inp']['load_center_mm']}.\n")
    header = "| Face | Type | Center (x, y, z) mm | Size (x, y, z) mm | Area mm2 |\n|---|---|---|---|---|"
    return f"""# {name}: static check in Inventor

Face numbers are those in `faces.png`. Coordinates are the part's own (mm).

## 1. Part
Open `part.step` (units mm).

## 2. Material (make a custom one; do not use Inventor's library values)
| Property | Value |
|---|---|
| Name | {material} |
| Young's modulus | {props['E_mpa'] / 1000:g} GPa |
| Poisson ratio | {props['nu']} |
| Density | {props['density_t_mm3'] * 1e12:g} kg/m^3 |
| Yield strength | {props['yield_mpa']:g} MPa |

## 3. Study
Environments > Stress Analysis > Create Study > Static, single point.

## 4. Constraint: fixed in {held}
{header}
{face_lines(record, inputs['support_faces'])}

## 5. Load: force by vector components, total over these faces
Fx = {fx:g} N, Fy = {fy:g} N, Fz = {fz:g} N
{patch}
{header}
{face_lines(record, inputs['load_faces'])}

## 6. Solve
Mesh and simulate. Halve the element size and solve again until the maximum displacement changes by less than 5%.

## 7. Record
In `../o3_table.csv`, fill in the `FILL` columns of this design: mass, maximum displacement, and the largest von
Mises stress farther than {radius:g} mm from the constrained faces (use probes). Stress next to a held face grows
with mesh refinement, so do not use the overall maximum or Inventor's minimum safety factor.
"""


# the quantities checked in Inventor, with the largest difference (%) that still passes
COMPARE = [("mass (g)", 2), ("max displacement (mm)", 10), ("max von Mises (MPa)", 20)]
FILL = [f"FILL {q}" for q, _ in COMPARE] + ["FILL notes"]        # typed in by hand
PASSES = "passes (" + "/".join(str(limit) for _, limit in COMPARE) + " %)"


def table_row(name, design, record):
    """One design of o3_table.csv: what to set up in Inventor, the pipeline's values and the empty FILL columns."""
    inputs, metrics = record["inputs"], record["metrics"]
    material, props = material_of(record)
    fx, fy, fz = inputs["load_force_n"]
    where = patch_position(record)
    row = {"design": name, "case": design["part"], "from_run": design["run"], "score": round(design["score"], 4),
           "near_limit": design["near_limit"],
           "material": material, "E (GPa)": f"{props['E_mpa'] / 1000:g}", "Poisson ratio": props["nu"],
           "density (kg/m^3)": f"{props['density_t_mm3'] * 1e12:g}", "yield (MPa)": f"{props['yield_mpa']:g}",
           "fixed directions": held_directions(record),
           "fixed faces": face_list(record, inputs["support_faces"]),
           "force Fx (N)": f"{fx:g}", "force Fy (N)": f"{fy:g}", "force Fz (N)": f"{fz:g}",
           "load faces": face_list(record, inputs["load_faces"]),
           "load area": (f"only within {LOAD_PATCH_RADIUS_MM:g} mm of {where}, centered at "
                         f"{record['inp']['load_center_mm']}" if where else "whole faces"),
           "stress: ignore within (mm) of fixed faces": f"{inputs['singular_radius_mm']:g}"}
    values = (f"{metrics['mass_t'] * 1e6:.1f}", f"{metrics['max_disp_mm']:.4g}", f"{metrics['design_stress_mpa']:.4g}")
    for (quantity, _), value in zip(COMPARE, values):
        row.update({f"pipeline {quantity}": value, f"FILL {quantity}": "", f"diff {quantity} %": ""})
    row.update({PASSES: "", "FILL notes": ""})
    return row


def compare(row):
    """Fill the diff and passes columns of a row from what was typed into it."""
    passed = []
    for quantity, limit in COMPARE:
        try:
            diff = (float(row[f"FILL {quantity}"]) / float(row[f"pipeline {quantity}"]) - 1) * 100
        except (TypeError, ValueError, ZeroDivisionError):  # not filled in yet, or not a number
            row[f"diff {quantity} %"] = ""
            continue
        row[f"diff {quantity} %"] = f"{diff:+.1f}"
        passed.append(abs(diff) <= limit)
    row[PASSES] = ("" if len(passed) < len(COMPARE) else "yes" if all(passed) else "no")


def filled_rows(path):
    """The rows of an earlier o3_table.csv that have something typed in. They are kept as they are."""
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in ["design", "from_run", *FILL] if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path} has no column {missing}: it was left as it is. Save it as a comma-separated "
                             "CSV with its column names unchanged, or move it away to start a new table.")
        rows = list(reader)
    if any(None in row for row in rows):
        raise SystemExit(f"{path} has cells to the right of its last column: it was left as it is. Move them into "
                         "FILL notes.")
    return [row for row in rows if any((row[c] or "").strip() for c in FILL)]


def o3(count):
    candidates = []
    for done in sorted(OUT.glob("*/*/done")):
        folder, part = done.parent, done.parent.name.split(".")[0]
        if not (folder / "session.json").exists() or part not in TRUTH:
            continue
        for d in valid_designs(folder, TRUTH[part]):
            candidates.append({**d, "part": part, "folder": folder, "run": folder.relative_to(OUT).as_posix()})
    print(f"{len(candidates)} valid designs in runs/{OUT.name}")

    def kind(run):                      # the steering mode of an O2a run, else the experiment
        return run.split(".")[-2] if run.startswith("o2a/") else run.split("/")[0]

    def label(d):                       # the design's folder; the four O2a modes share the ids of their plan
        return f"{d['part']}_{d['design']}"

    path = OUT / "inventor" / "o3_table.csv"
    rows = filled_rows(path)            # designs already checked stay, and count towards the total
    valid = {(label(d), d["run"]) for d in candidates}
    for row in rows:
        row["still valid"] = "yes" if (row["design"], row["from_run"]) in valid else "no"
    kept = {row["design"] for row in rows}
    picked = [{"part": row["design"].split("_")[0], "run": row["from_run"]} for row in rows]
    candidates = [d for d in candidates if label(d) not in kept]

    while candidates and len(picked) < count:
        def rank(d):                    # a new part first, then a new run type, then away from the limits
            return (sum(p["part"] == d["part"] for p in picked),
                    sum(kind(p["run"]) == kind(d["run"]) for p in picked),
                    d["near_limit"], -d["score"])

        best = min(candidates, key=rank)
        candidates.remove(best)
        record = sim_record(best["folder"], best["step"], best["result"])
        if record is None:
            print(f"skipped {best['design']} ({best['run']}): no matching simulation record")
            continue
        name = label(best)
        candidates = [d for d in candidates if label(d) != name]
        target = OUT / "inventor" / name
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy(best["step"], target / "part.step")
        picture = best["result"].get("view_path")
        if picture and (REPO / picture).exists():
            shutil.copy(REPO / picture, target / "faces.png")
        (target / "instructions.md").write_text(instructions(name, record))
        picked.append(best)
        rows.append({**table_row(name, best, record), "still valid": "yes"})

    if not rows:
        print("o3: no valid design to check")
        return
    for row in rows:
        compare(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"TABLE {path}  ({len(rows)} designs)\nFill in: {', '.join(FILL)}. Then run this again for the differences.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("section", choices=["o1a", "o1b", "o2a", "o2b", "o3"])
    ap.add_argument("-n", type=int, default=5, help="o3: how many designs")
    args = ap.parse_args()
    if args.section == "o3":
        o3(args.n)
    else:
        {"o1a": o1a, "o1b": o1b, "o2a": o2a, "o2b": o2b}[args.section]()


if __name__ == "__main__":
    main()
