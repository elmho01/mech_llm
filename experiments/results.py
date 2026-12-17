"""Turn the runs of run_tests.ipynb into two tables.

    cad-env/bin/python experiments/results.py

runs/experiment/results.csv has one row per run, summary.csv the average of each test, wording and variant.
designs.csv has one row per solved design, with the STEP file and the values to check it against in Inventor.

Campaign columns beyond the obvious:
  found_one        1 when at least one design meets the true limits
  solves_to_first  solves finished up to and including the first such design; blank when there is none, so read its
                   average together with found_one
  wasted_usd, wasted_cpu_h, wasted_gpu_h    spent on design, setup and solve launches that failed or were cancelled
  ctrl_calls, ctrl_tokens, ctrl_usd, ctrl_s    the controller's and scheduler's model calls; 0 in static and rules
"""
import csv
import json
import math
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent
OUT = REPO / "runs/experiment"
GOAL = json.loads((REPO / "settings/value_table.json").read_text())["goal"]["feasible_designs"]
COLUMNS = ["test", "case", "variant", "repeat",
           "refused", "fields_right", "fields_assumed", "answered",                      # intake runs
           "goal_met", "feasible", "meet_true_limits", "solved", "failed", "cpu_h", "gpu_h", "minutes",  # campaigns
           "found_one", "solves_to_first", "wasted_usd", "wasted_cpu_h", "wasted_gpu_h",
           "ctrl_calls", "ctrl_tokens", "ctrl_usd", "ctrl_s",
           "usd"]

SCORED = ["envelope", "load", "material", "max_disp_mm", "max_mass_g", "min_safety_factor", "priorities"]

TRUTH_FILE = REPO.parent / "answers/true_values.json"       # written by whoever writes the test prompts
NUMBERS = ["load_n", "max_disp_mm", "max_mass_g", "min_safety_factor"]


def load_truth(path=TRUTH_FILE):
    """{test name: its true values}. Stops with the reason when a value is missing, so nothing is scored against a
    blank. The template is experiments/templates/true_values.json."""
    if not path.exists():
        raise SystemExit(f"no true values: {path} does not exist (template: experiments/templates/true_values.json)")
    truth = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")}
    materials = (REPO / "stages/sim_job.py").read_text()
    for name, t in truth.items():
        bad = [k for k in NUMBERS if not t.get(k, 0) > 0]
        if len(t.get("envelope_mm", [])) != 3 or not all(x > 0 for x in t["envelope_mm"]):
            bad.append("envelope_mm")
        if f'"{t.get("material")}": {{' not in materials:
            bad.append("material")
        if t.get("priority") not in ("mass", "stiffness"):
            bad.append("priority")
        bad += [f"replies.{k}" for k, v in t.get("replies", {}).items() if not v.strip()]
        if bad:
            raise SystemExit(f"{path}: {name}: fill in {', '.join(bad)}")
    return truth


TRUTH = load_truth()


def answer(part, field):
    """The correct reply to a question about one value; "" when there is none, which keeps the assumed value."""
    t = TRUTH.get(part)
    if t is None:
        return ""
    if field in t.get("replies", {}):
        return t["replies"][field]
    return {"material": t["material"],
            "max_disp_mm": f"deflection at most {t['max_disp_mm']} mm",
            "max_mass_g": f"mass at most {t['max_mass_g']} g",
            "min_safety_factor": f"safety factor at least {t['min_safety_factor']}",
            "priorities": "low mass matters more than extra stiffness" if t["priority"] == "mass"
                          else "stiffness matters more than low mass"}.get(field, "")


def ledger(folder):
    """The rows of a run's ledger.csv (ledger.py): one per stage launch and per kind of model call."""
    path = folder / "ledger.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def total(rows, *columns):
    return sum(float(r[c] or 0) for r in rows for c in columns)


def usd(folder):
    return total(ledger(folder), "usd")


def overheads(rows):
    """What was spent on failed launches, and what the controller itself cost."""
    wasted = [r for r in rows if r["stage"] in ("design", "setup", "solve") and r["status"] != "success"]
    ctrl = [r for r in rows if r["stage"] == "controller"]
    return {"wasted_usd": total(wasted, "usd"), "wasted_cpu_h": total(wasted, "cpu_hours"),
            "wasted_gpu_h": total(wasted, "gpu_hours"), "ctrl_calls": int(total(ctrl, "model_calls")),
            "ctrl_tokens": int(total(ctrl, "cloud_tokens", "local_in_tokens", "local_out_tokens")),
            "ctrl_usd": total(ctrl, "usd"), "ctrl_s": total(ctrl, "wall_s")}


def fields_right(criteria, truth):
    """How many of the seven values agree with the true ones (load and envelope within 5%)."""
    v = {k: x["value"] for k, x in criteria.items() if isinstance(x, dict)}
    sizes = sorted(hi - lo for lo, hi in v["envelope"].values())
    return sum([all(abs(a - b) <= 0.05 * b for a, b in zip(sizes, sorted(truth["envelope_mm"]))),
                abs(math.hypot(*v["load"]) - truth["load_n"]) <= 0.05 * truth["load_n"],
                v["material"] == truth["material"],
                math.isclose(v["max_disp_mm"], truth["max_disp_mm"], rel_tol=0.01),
                math.isclose(v["max_mass_g"], truth["max_mass_g"], rel_tol=0.01),
                math.isclose(v["min_safety_factor"], truth["min_safety_factor"], rel_tol=0.01),
                max(v["priorities"], key=v["priorities"].get) == truth["priority"]])


def passes(criteria, result, truth):
    """Whether a solved design meets the TRUE limits. The analysis is linear, so results scale with the load."""
    if result["status"] != "success" or criteria["material"]["value"] != truth["material"]:
        return False
    scale = truth["load_n"] / math.hypot(*criteria["load"]["value"])
    m = result["metrics"]
    return (m["mass_g"] <= truth["max_mass_g"] and m["max_disp_mm"] * scale <= truth["max_disp_mm"]
            and m["safety_factor"] / scale >= truth["min_safety_factor"])


def meeting(session):
    """(round, design) of every design that counts toward the goal, as the session counted them: not discarded, not
    left unconfirmed, not under criteria since changed, and a script made twice counts once. A session.json from
    before the session wrote this list: the rows that meet the limits and are neither discarded nor unconfirmed."""
    if "meeting" in session:
        return {(m["round"], m["design_id"]) for m in session["meeting"]}
    return {(d["round"], d["design"]) for r in session["rounds"] for d in r["designs"]
            if d.get("meets_every_limit") and not d.get("unconfirmed") and not d.get("discarded")}


def row(test, folder):
    part, wording, variant, repeat = folder.name.split(".")
    out = {"test": test, "case": f"{part}.{wording}", "variant": variant, "repeat": repeat[1:], "usd": usd(folder)}
    if (folder / "intake.json").exists():
        intake = json.loads((folder / "intake.json").read_text())
        out["refused"] = int(intake["status"] == "unsupported")
        if intake["status"] == "ok" and part in TRUTH:
            criteria = intake["criteria"]
            out["fields_right"] = fields_right(criteria, TRUTH[part])
            out["fields_assumed"] = sum(criteria[k]["source"] == "assumed" for k in SCORED)
            out["answered"] = int(bool(intake["answers"]))
        return out
    if not (folder / "session.json").exists():
        return None
    session = json.loads((folder / "session.json").read_text())
    rounds = session["rounds"]
    feasible = len(meeting(session))
    results = [json.loads(p.read_text()) for p in folder.rglob("result.json")]
    budget = folder / "budget.json"
    spent = json.loads(budget.read_text()).get("spent", {}) if budget.exists() else {}
    if test == "t3":            # the shared plan's cost, so T3 compares with T6
        out["usd"] += usd(OUT / "t3_plans" / f"{part}.{wording}.{repeat}")
    out.update(goal_met=int(feasible >= GOAL), feasible=feasible,
               solved=sum(r["status"] == "success" for r in results),
               failed=sum(r["status"] in ("failed", "crashed") for r in results),
               cpu_h=spent.get("cpu_hours", 0), gpu_h=spent.get("gpu_hours", 0),
               minutes=int((folder / "done").read_text()) / 60)
    rows = ledger(folder)
    out.update(overheads(rows))
    if part in TRUTH:
        good = [r["design_id"] for r in results if passes(rounds[0]["criteria"], r, TRUTH[part])]
        out["meet_true_limits"], out["found_one"] = len(good), int(bool(good))
        solves = [r for r in rows if r["stage"] == "solve"]         # in the order they finished
        first = next((i for i, r in enumerate(solves, 1) if r["status"] == "success" and r["design_id"] in good), None)
        if first:
            out["solves_to_first"] = first
    return out


def designs(folder):
    """One row per solved design of a campaign: its STEP file and what an Inventor check needs."""
    if not (folder / "session.json").exists():
        return []
    session = json.loads((folder / "session.json").read_text())
    counted = {design for _, design in meeting(session)}
    known = {d["design"]: (d["design"] in counted, r["criteria"]) for r in session["rounds"] for d in r["designs"]}
    out = []
    for path in sorted(folder.rglob("result.json")):
        r = json.loads(path.read_text())
        if r["status"] != "success" or r["design_id"] not in known:
            continue
        meets, c = known[r["design_id"]]
        m = r["metrics"]
        out.append({"run": str(folder.relative_to(OUT)), "design": r["design_id"], "meets_limits": int(meets),
                    "material": c["material"]["value"], "load_N": c["load"]["value"],
                    "fixed_directions": c["support_dofs"]["value"], "mass_g": round(m["mass_g"], 1),
                    "max_disp_mm": m["max_disp_mm"], "safety_factor": round(m["safety_factor"], 2),
                    "step_file": r["step_path"], "faces_picture": r.get("view_path")})
    return out


def write(name, columns, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows in {OUT / name}")


def main():
    rows = [row(done.parent.parent.name, done.parent) for done in sorted(OUT.glob("t*/*/done"))
            if done.parent.parent.name != "t3_plans" and ".unfinished_" not in done.parent.name]
    rows = [r for r in rows if r and r["case"].startswith("test")]
    unscored = sorted({r["case"].split(".")[0] for r in rows if r["test"] in ("t1", "t4")} - set(TRUTH))
    if unscored:
        print(f"WARNING: no true values for {', '.join(unscored)}: those runs are not scored")
    if not rows:
        raise SystemExit(f"no finished runs in {OUT}")
    write("results.csv", COLUMNS, rows)

    solved = [d for done in sorted(OUT.glob("t*/test*/done")) if ".unfinished_" not in done.parent.name
              for d in designs(done.parent)]
    if solved:
        write("designs.csv", list(solved[0]), solved)

    groups = {}
    for r in rows:
        groups.setdefault((r["test"], r["case"].split(".")[1], r["variant"]), []).append(r)
    numbers = COLUMNS[4:]
    summary = []
    for (test, wording, variant), group in sorted(groups.items()):
        line = {"test": test, "wording": wording, "variant": variant, "runs": len(group)}
        for c in numbers:
            values = [r[c] for r in group if c in r]
            line[c] = round(sum(values) / len(values), 4) if values else ""
        summary.append(line)
    write("summary.csv", ["test", "wording", "variant", "runs", *numbers], summary)
    for line in summary:
        print(line["test"], line["wording"], line["variant"],
              " ".join(f"{k}={line[k]}" for k in ["runs", *numbers] if line[k] != ""))


if __name__ == "__main__":
    main()
