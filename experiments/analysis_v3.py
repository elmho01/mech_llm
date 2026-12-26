"""Tables, plots and the Inventor export of run_experiments_v3.ipynb. No model calls and no runs.

    cad-env/bin/python experiments/analysis_v3.py o1a | o1b | o2a | o2b
    cad-env/bin/python experiments/analysis_v3.py o3 [--from runs/experiment_v2] [-n 5]

Tables (CSV) and plots (PNG) go to runs/experiment_v3/report/, the Inventor folders to runs/experiment_v3/inventor/.
o1a plots the scored table of experiment v2 (runs/experiment_v2/report/o1a_fields.csv); the rest reads experiment v3.

O1 PLOTS: each part counts equally: a part's runs are averaged first, then the parts. Error bars
are the standard error over the parts. In O1b a run without a valid design scores 0.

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

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import truth as T                                                  # noqa: E402
from core.loading import MATERIALS                                 # noqa: E402
from stages.prepare import LOAD_PATCH_RADIUS_MM                    # noqa: E402

OUT = REPO / "runs" / os.environ.get("EXPERIMENT", "experiment_v3")
REPORT = OUT / "report"
O1A_SCORED = REPO / "runs/experiment_v2/report/o1a_fields.csv"      # O1a was not rerun for v3
O1A_TITLE = "Experiment 1a: Filling In Missing Requirements"
O1B_TITLE = "Experiment 1b: Effect of Clarifying Questions on Designs"

# ---- numbers you may want to change ----
W_PRIORITY = 0.7            # score weight of the true priority; the other objective gets the rest
CPU_W_PER_CORE = 6.0        # ASSUMED watts of one busy CPU thread: loaded package power / 24 threads
FIT_MM = 0.1                # envelope tolerance, as agents/cad_review.py
NEAR = 0.20                 # a result this close to a limit is flagged, as refine_margin in controller/base.py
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
    """Run folders under runs/experiment_v3 that match and have finished."""
    folders = [p.parent for p in sorted(OUT.glob(pattern + "/done"))]
    commits = {(f / "commit.txt").read_text() for f in folders if (f / "commit.txt").exists()}
    if len(commits) > 1 or any("uncommitted" in c for c in commits):
        print(f"WARNING: these runs were not all made from one committed version: {sorted(commits)}")
    return folders


def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def by_part(pairs):
    """(mean, standard error) over parts of (part, value) pairs. A part's runs are averaged first, so every part has
    the same weight however many runs it has."""
    parts = {}
    for part, value in pairs:
        parts.setdefault(part, []).append(value)
    means = [sum(v) / len(v) for v in parts.values()]
    error = statistics.stdev(means) / math.sqrt(len(means)) if len(means) > 1 else 0.0
    return sum(means) / len(means), error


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
    REPORT.mkdir(parents=True, exist_ok=True)
    figure.savefig(REPORT / name, dpi=160, bbox_inches="tight")
    plt.close(figure)
    print(f"PLOT {REPORT / name}")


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

def score_intakes():
    """One row per run and field of the o1a runs under OUT, scored as in experiment v2."""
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
    # experiment_v3 keeps the scoring made in v2 (the true values changed since); later experiments score their own runs
    if OUT.name == "experiment_v3":
        if not O1A_SCORED.exists():
            raise SystemExit(f"missing {O1A_SCORED}")
        with open(O1A_SCORED, newline="") as f:
            rows = list(csv.DictReader(f))
    else:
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

    # per run: [stated right, assumed right, stated wrong, assumed wrong]; the right ones are stacked first
    counts = {level: {} for level in levels}
    for r in rows:
        run = counts[r["level"]].setdefault((r["case"], r["repeat"]), [0, 0, 0, 0])
        run[(0 if r["right_before"] else 2) + (0 if r["source"] == "stated" else 1)] += 1

    def over_parts(level, value):
        return by_part((case.split(".")[0], value(run)) for (case, _), run in counts[level].items())

    x = range(len(levels))
    figure, ax = plt.subplots(figsize=(7, 4.5))
    bottom = [0] * len(levels)
    for i, (label, color) in enumerate([("stated, right", "#0072B2"), ("assumed, right", "#9ECAE9"),
                                        ("stated, wrong", "#D55E00"), ("assumed, wrong", "#F4B183")]):
        heights = [over_parts(v, lambda run: run[i])[0] for v in levels]
        ax.bar(x, heights, bottom=bottom, color=color, label=label)
        bottom = [b + h for b, h in zip(bottom, heights)]
    # error bars on the top of "stated, right" and on the top of all right fields, side by side
    for shift, value in ((-0.12, lambda run: run[0]), (0.12, lambda run: run[0] + run[1])):
        points = [over_parts(v, value) for v in levels]
        ax.errorbar([i + shift for i in x], [m for m, _ in points], yerr=[e for _, e in points], fmt="none",
                    ecolor="black", capsize=4)
    ax.set_xticks(list(x), levels)
    ax.set_ylim(0, 7.3)
    ax.set_ylabel("fields per run (of 7)")
    ax.set_title(O1A_TITLE)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(figure, "o1_1_stated_assumed.png")

    figure, ax = plt.subplots(figsize=(9, 4.5))
    for i, level in enumerate(levels):
        points = [(NUMERIC.index(f) + 0.22 * (i - 1), e) for f, v, e in errors if v == level]
        if points:
            ax.scatter(*zip(*points), label=level, alpha=0.7)
    ax.axhspan(-10, 10, color="#cccccc", alpha=0.3, label="within 10%")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xticks(range(len(NUMERIC)), NUMERIC)
    ax.set_ylabel("error of the assumed value (%)")
    ax.set_title("2. How close assumed values are to the true ones")
    ax.legend()
    save(figure, "o1_2_error.png")

    figure, ax = plt.subplots(figsize=(7, 4.5))
    for shift, key, label, color in ((-0.2, "right_before", "without questions", "#999999"),
                                     (0.2, "right_after", "after questions", "#009E73")):
        points = []
        for level in levels:
            right = {}                      # fields right in each run
            for r in rows:
                if r["level"] == level:
                    run = (r["case"], r["repeat"])
                    right[run] = right.get(run, 0) + r[key]
            points.append(by_part((case.split(".")[0], n) for (case, _), n in right.items()))
        ax.bar([i + shift for i in x], [m for m, _ in points], 0.4, yerr=[e for _, e in points], capsize=4,
               label=label, color=color)
    ax.set_xticks(list(x), levels)
    ax.set_ylim(0, 7.3)
    ax.set_ylabel("fields right per run (of 7)")
    ax.set_title(O1A_TITLE)
    ax.legend()
    save(figure, "o1_3_recovered.png")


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


def valid_designs(folder, truth=None):
    """The valid designs of one campaign. truth None: judge each design by its own round's criteria (O3 on runs
    made before v3)."""
    if "/".join(folder.parts[-3:]) in rejected_runs():       # wrong mounting or load position
        return []
    session = read(folder / "session.json")
    known = {d["design"]: (r["criteria"], d.get("discarded", False))
             for r in session["rounds"] for d in r["designs"]}
    out, seen = [], set()
    for path in sorted(folder.rglob("result.json")):
        r = read(path)
        if r["status"] != "success" or r["design_id"] not in known:
            continue
        criteria, discarded = known[r["design_id"]]
        if discarded:
            continue
        v = values_of(criteria)
        limits = truth or {"envelope_mm": sizes(v), "load_n": math.hypot(*v["load"]), "material": v["material"],
                           "max_disp_mm": v["max_disp_mm"], "max_mass_g": v["max_mass_g"],
                           "min_safety_factor": v["min_safety_factor"],
                           "priority": max(v["priorities"], key=v["priorities"].get)}
        if v["material"] != limits["material"]:
            continue
        scale = limits["load_n"] / math.hypot(*v["load"])            # linear analysis: results scale with the load
        m = r["metrics"]
        mass, disp, safety = m["mass_g"], m["max_disp_mm"] * scale, m["safety_factor"] / scale
        if not (mass <= limits["max_mass_g"] and disp <= limits["max_disp_mm"]
                and safety >= limits["min_safety_factor"]):
            continue
        step = pathlib.Path(r["step_path"])
        step = step if step.is_absolute() else REPO / step
        script = step.with_suffix(".py")
        key = script.read_text() if script.exists() else str(step)
        if key in seen or not fits(step, limits["envelope_mm"]):
            continue
        seen.add(key)
        w_mass = W_PRIORITY if limits["priority"] == "mass" else 1 - W_PRIORITY
        score = w_mass * (1 - mass / limits["max_mass_g"]) + (1 - w_mass) * (1 - disp / limits["max_disp_mm"])
        near = any(abs(value / limit - 1) <= NEAR for value, limit in
                   ((mass, limits["max_mass_g"]), (disp, limits["max_disp_mm"]),
                    (safety, limits["min_safety_factor"])))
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
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, key, label in ((axes[0], "best_score", "best score"), (axes[1], "valid", "valid designs per run")):
        for mode in MODES:
            here = [r for r in rows if r["mode"] == mode]
            if not here:
                continue
            for r in here:
                ax.scatter(r["usd_total"], r[key] or 0, s=26, color=COLORS[mode])
            cost_mean = by_part((r["case"], r["usd_total"]) for r in here)[0]
            value = by_part((r["case"], r[key] or 0) for r in here)[0]
            good = sum(r["any_valid"] for r in here)
            ax.scatter(cost_mean, value, s=120, marker="D", facecolors="none", edgecolors=COLORS[mode], linewidths=2,
                       label=f"{mode} mean ({good} of {len(here)} runs valid)")
        ax.set_xlim(left=0)
        ax.margins(y=0.08)                                                  # room for the markers at 0
        ax.set_xlabel("cost per run ($)")
        ax.set_ylabel(label)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8)
    figure.suptitle("Experiment 2a: Steering Modes")
    save(figure, "o2_steering_modes.png")


def o2b():
    batch = []
    for folder in finished("o2b_one_round/*"):
        part, repeat = folder.name.split(".")
        batch.append({"case": part, "repeat": repeat, "arm": "one round", **campaign_row(folder, part)})
    have = {(r["case"], r["repeat"]) for r in batch}
    rounds = [{**{k: v for k, v in r.items() if k != "mode"}, "arm": "2 rounds"} for r in o2a_rows()
              if r["mode"] == "rules" and (r["case"], r["repeat"]) in have]
    have = {(r["case"], r["repeat"]) for r in rounds}
    batch = [r for r in batch if (r["case"], r["repeat"]) in have]
    rows = sorted(rounds + batch, key=lambda r: (r["case"], r["repeat"], r["arm"]))
    table("o2b_runs", rows, show=False)
    table("o2b_summary", group_summary(rows, "arm", ["2 rounds", "one round"]))
    if not rows:
        return
    cases = sorted({r["case"] for r in rows})
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (key, title) in zip(axes, [("valid", "valid designs"), ("best_score", "best score"),
                                       ("usd_total", "cost, $")]):
        for shift, arm, color in ((-0.2, "2 rounds", "#0072B2"), (0.2, "one round", "#D55E00")):
            heights = [mean([r[key] for r in rows if r["case"] == c and r["arm"] == arm]) or 0 for c in cases]
            ax.bar([i + shift for i in range(len(cases))], heights, 0.4, label=arm, color=color)
        ax.set_xticks(range(len(cases)), cases, rotation=45, ha="right")
        ax.set_title(title)
    axes[0].legend()
    save(figure, "o2b_rounds_vs_batch.png")


def o1b():
    rows = []
    for folder in finished("o1b/*"):
        part, level, arm, repeat = folder.name.split(".")
        if level == "full":                 # the reference: everything stated, nothing to ask
            arm = "stated"
        rows.append({"case": part, "level": level, "arm": arm, "repeat": repeat, "path": folder,
                     **campaign_row(folder, part)})
    if not finished("o1b/*.full.*"):        # v3_1: the reference is the O2a llm run, so it is not made twice
        for folder in finished("o2a/*.llm.*"):
            part, _, repeat = folder.name.split(".")
            rows.append({"case": part, "level": "full", "arm": "stated", "repeat": repeat, "path": folder,
                         **campaign_row(folder, part, OUT / "o2a_plans" / f"{part}.{repeat}")})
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
            ax.scatter([i - 0.2] * len(here), [v for _, v in here], color="black", s=12)      # single runs
        ax.set_xticks(range(len(groups)), groups, rotation=25, ha="right")
        ax.set_title(title)
    figure.suptitle(O1B_TITLE)
    save(figure, "o1_4_performance.png")
    plot_change(rows)


def plot_change(rows):
    """O1b: each part's change in best score with the questions as a bar, then the mean change with its 95% interval."""
    t95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,       # two-sided t, by degrees of freedom
           6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
           15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
           23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045}     # (up to 30 parts)
    parts = sorted({r["case"] for r in rows}, key=lambda p: int(re.search(r"\d+", p).group()))    # 2 before 10
    mean_at = len(parts) + 0.2                                       # a small gap before the mean
    figure, ax = plt.subplots(figsize=(max(6, 0.9 * len(parts)), 4))
    ax.axhline(0, color="black", linewidth=0.8)
    out = []
    for level, offset, color in (("partial", -0.2, "#E69F00"), ("vague", 0.2, "#0072B2")):
        changes = []
        for k, part in enumerate(parts):
            score = {}
            for arm in ("inactive", "active"):
                here = [r["best_score"] or 0 for r in rows if (r["case"], r["level"], r["arm"]) == (part, level, arm)]
                if here:                                            # no valid design: score 0
                    score[arm] = sum(here) / len(here)
            if len(score) < 2:
                continue
            change = score["active"] - score["inactive"]
            changes.append(change)
            ax.bar(k + offset, change, width=0.38, color=color, label=None if len(changes) > 1 else level)
            if abs(change) < 0.005:                                 # a bar of height 0 cannot be seen
                ax.annotate("0", (k + offset, 0), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9)
            out.append({"level": level, "part": part, "change": round(change, 4)})
        if len(changes) < 2:
            continue
        middle = sum(changes) / len(changes)
        half = t95[len(changes) - 1] * statistics.stdev(changes) / math.sqrt(len(changes))
        ax.bar(mean_at + offset, middle, width=0.38, color=color, alpha=0.5, yerr=half, capsize=4)
        out.append({"level": level, "part": "mean", "change": round(middle, 4),
                    "low": round(middle - half, 4), "high": round(middle + half, 4)})
    table("o1b_change", out)
    ax.set_xticks([*range(len(parts)), mean_at], [*(f"part {k + 1}" for k in range(len(parts))), "mean"])
    ax.set_ylabel("change in best score with questions")
    ax.set_title("Experiment 1b: Change in Best Score per Part")
    ax.legend(title="description", fontsize=9)
    save(figure, "o1_5_change.png")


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


def instructions(name, record, result):
    inputs, metrics = record["inputs"], record["metrics"]
    material = inputs["material"]
    props = MATERIALS[material] if isinstance(material, str) else material
    fx, fy, fz = inputs["load_force_n"]
    held = ", ".join("XYZ"[d - 1] for d in inputs["support_dofs"])
    radius = inputs["singular_radius_mm"]
    point, faces = inputs.get("load_point"), {f["face"]: f for f in record["faces"]}
    patch = ""                  # as stages/prepare.py: a load position on flat faces loads only a patch of them
    if point and all(faces[n]["type"] == "Plane" for n in inputs["load_faces"]):
        where = ", ".join(f"{a} = {v:g}" for a, v in zip("xyz", point) if v is not None)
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
Stress next to a held face grows with mesh refinement, so read the largest von Mises stress farther than
{radius:g} mm from the constrained faces (use probes). Inventor's own minimum safety factor includes those spikes.

| Quantity | Pipeline | Inventor | Difference % | Pass within |
|---|---|---|---|---|
| Mass (g) | {metrics['mass_t'] * 1e6:.1f} | | | 2% |
| Max displacement (mm) | {metrics['max_disp_mm']:.4g} | | | 10% |
| Max von Mises beyond {radius:g} mm (MPa) | {metrics['design_stress_mpa']:.4g} | | | 20% |
| Safety factor from that stress | {metrics['safety_factor']:.2f} | | | |
"""


def o3(source, count):
    root = REPO / source
    earlier = root.resolve() != OUT.resolve()
    candidates = []
    for done in sorted(root.glob("*/*/done")):
        folder, part = done.parent, done.parent.name.split(".")[0]
        if not (folder / "session.json").exists() or (not earlier and part not in TRUTH):
            continue
        for d in valid_designs(folder, None if earlier else TRUTH[part]):
            candidates.append({**d, "part": part, "folder": folder, "run": str(folder.relative_to(root))})
    print(f"{len(candidates)} valid designs in {source}"
          + (" (judged by each run's own criteria)" if earlier else ""))

    picked, rows = [], []
    while candidates and len(picked) < count:
        def rank(d):                        # a new part first, then a new run type, then away from the limits
            return (sum(p["part"] == d["part"] for p in picked),
                    sum(p["run"].split(".")[-2:][0] == d["run"].split(".")[-2:][0] for p in picked),
                    d["near_limit"], -d["score"])

        best = min(candidates, key=rank)
        candidates.remove(best)
        record = sim_record(best["folder"], best["step"], best["result"])
        if record is None:
            print(f"skipped {best['design']} ({best['run']}): no matching simulation record")
            continue
        name = f"{best['part']}_{best['design']}"
        target = OUT / "inventor" / name
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy(best["step"], target / "part.step")
        picture = best["result"].get("view_path")
        if picture and (REPO / picture).exists():
            shutil.copy(REPO / picture, target / "faces.png")
        (target / "instructions.md").write_text(instructions(name, record, best["result"]))
        picked.append(best)
        rows.append({"folder": f"runs/{OUT.name}/inventor/{name}", "from_run": best["run"],
                     "score": round(best["score"], 4), "near_limit": best["near_limit"]})
    table("o3_inventor", rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("section", choices=["o1a", "o1b", "o2a", "o2b", "o3"])
    ap.add_argument("--from", dest="source", default=f"runs/{OUT.name}", help="o3: where to look for designs")
    ap.add_argument("-n", type=int, default=5, help="o3: how many designs")
    args = ap.parse_args()
    if args.section == "o3":
        o3(args.source, args.n)
    else:
        {"o1a": o1a, "o1b": o1b, "o2a": o2a, "o2b": o2b}[args.section]()


if __name__ == "__main__":
    main()
