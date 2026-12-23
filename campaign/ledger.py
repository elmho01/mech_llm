"""AuCaM's ledger as a table, one row per stage.

The books of a session. Every stage and every model call of a round runs as an AuCaM workflow; AuCaM charges it and
hands the controller a WorkflowResult, which file() puts on its row. The plan and evolution calls between rounds are
not AuCaM's: a plain model call, counted by a meter and booked here (book). Nothing is priced here.

One row per
  design, setup or solve launch of a design    the stage and the model calls it asked for, together
  round, stage "controller"                    the controller's and the scheduler's model calls of that round
  round, stage "planner"                       fresh variants asked for during that round
  round, stage "plan"                          the criteria and design plan of that round (plain calls)
  round, stage "evolution"                     the evolution agent's review before that round (plain calls)

cpu_hours, gpu_hours and usd are what AuCaM charged (WorkflowResult.spent). Tokens are what the workflows reported
to AuCaM, and so is usd when the campaign has no dollar limit (AuCaM then charges none). wall_s is the stage's run
time, or for a row of model calls the calls' run times added up. spending(rows) adds rows up in the dimensions of a
spending limit: that, not AuCaM's campaign, is what a session has spent, because each round is its own campaign.

    <session folder>/ledger.csv      the rows, rewritten on every change
    <session folder>/budget.json     AuCaM's totals of the running round against its limits
"""
import csv
import json
import os
import pathlib
import threading

from campaign import calls

LEDGER_FILE, BUDGET_FILE = "ledger.csv", "budget.json"
STAGE_ROWS = ("design", "setup", "solve")
KEY = ("round", "stage", "design_id", "launch_no")
NUMBERS = {"wall_s": float, "cpu_hours": float, "gpu_hours": float, "model_calls": int, "local_in_tokens": int,
           "local_out_tokens": int, "cloud_tokens": int, "usd": float}
COLUMNS = KEY + ("status", "ran_on") + tuple(NUMBERS) + ("note",)


def _blank(key):
    return {**dict(zip(KEY, key)), "status": "", "ran_on": "", **{k: t(0) for k, t in NUMBERS.items()}, "note": ""}


def _replace(path, write):
    """Write a file whole, so a reader never sees half of it."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        write(f)
    os.replace(tmp, path)


class Ledger:
    """The rows of one session. Thread-safe."""

    def __init__(self, folder):
        self.folder = pathlib.Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / LEDGER_FILE
        self._lock = threading.Lock()
        self._rows = {}                  # key -> row, in the order first charged
        self._budget = None

    def charge(self, key, result, *, call=None, status=None, ran_on=None, note=None):
        """Add one AuCaM WorkflowResult to the row `key` = (round, stage, design_id, launch_no). call: "local" or
        "cloud" for a model call workflow, None for a stage's own workflow."""
        spent, said = result.spent or {}, result.final_metrics or {}
        with self._lock:
            row = self._rows.setdefault(tuple(key), _blank(tuple(key)))
            row["cpu_hours"] += spent.get("cpu_hours") or 0.0
            row["gpu_hours"] += spent.get("gpu_hours") or 0.0
            row["usd"] += spent.get("usd", said.get("usd")) or 0.0
            row["cloud_tokens"] += int(said.get("cloud_tokens") or 0)
            if call:
                row["model_calls"] += 1
                if call == "local":
                    row["local_in_tokens"] += int(said.get("input_tokens") or 0)
                    row["local_out_tokens"] += int(said.get("output_tokens") or 0)
                if result.returncode != 0:
                    row["note"] = row["note"] or "a model call was cut off or failed"
                if row["stage"] not in STAGE_ROWS:
                    row["status"] = row["status"] or "ok"
                    row["wall_s"] += result.wall_time_s or 0.0
            else:
                row["wall_s"] += result.wall_time_s or 0.0
            if status:
                row["status"] = status
            if ran_on:
                row["ran_on"] = ran_on
            if note:
                row["note"] = note
            self._save()

    def file(self, result, cancel_note=""):
        """Put an AuCaM WorkflowResult on the row its workflow named. cancel_note: why AuCaM cancelled it, if it did."""
        score = result.final_score if isinstance(result.final_score, dict) else {}
        row = score.get("row")
        if not row:
            return
        if result.workflow_type in (calls.LOCAL_CALL, calls.CLOUD_CALL):
            return self.charge(row, result, call="local" if result.workflow_type == calls.LOCAL_CALL else "cloud")
        status = score.get("status")
        if status == "running":               # no stage record: AuCaM cancelled it, or it crashed
            status = "cancelled" if result.returncode == -1 else "crashed"
        self.charge(row, result, status=status, ran_on=score.get("ran_on"), note=cancel_note or score.get("reason"))

    def book(self, key, totals, wall_s):
        """Add what plain model calls (outside AuCaM) used, a meter's totals, to the row `key`."""
        with self._lock:
            row = self._rows.setdefault(tuple(key), _blank(tuple(key)))
            row["usd"] += totals["usd"]
            row["cloud_tokens"] += totals["cloud_tokens"]
            row["gpu_hours"] += totals["gpu_s"] / 3600
            row["model_calls"] += totals["calls"]
            if totals["local_tokens"]:
                row["local_in_tokens"] += totals["input_tokens"]
                row["local_out_tokens"] += totals["output_tokens"]
            row["wall_s"] += wall_s
            row["status"] = row["status"] or "ok"
            self._save()

    def _save(self):                     # the lock is held
        def write(f):
            out = csv.DictWriter(f, fieldnames=COLUMNS)
            out.writeheader()
            for row in self._rows.values():
                out.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
        _replace(self.path, write)

    def rows(self, **match):
        with self._lock:
            return [dict(r) for r in self._rows.values() if all(r.get(k) == v for k, v in match.items())]

    def budget(self, view):
        """Keep AuCaM's campaign totals (obs["budget"]) on disk for live_view.py."""
        now = {k: dict(view.get(k) or {}) for k in ("limits", "spent", "in_flight")}
        if now != self._budget:
            self._budget = now
            _replace(self.folder / BUDGET_FILE, lambda f: json.dump(now, f))


def read(folder):
    """The rows in <folder>/ledger.csv, numbers as numbers; [] without the file."""
    try:
        with open(pathlib.Path(folder) / LEDGER_FILE, newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            for k, t in NUMBERS.items():
                row[k] = t(float(row[k] or 0))
            row["round"], row["launch_no"] = int(row["round"] or 0), int(row["launch_no"] or 0)
        return rows
    except (OSError, ValueError, KeyError, csv.Error):
        return []


def total(rows):
    """The number columns of `rows` added up."""
    return {k: round(sum(r.get(k) or 0 for r in rows), 8) if t is float else sum(r.get(k) or 0 for r in rows)
            for k, t in NUMBERS.items()}


def spending(rows):
    """`rows` added up in the dimensions of a spending limit."""
    t = total(rows)
    return {"usd": t["usd"], "cpu_hours": t["cpu_hours"], "gpu_hours": t["gpu_hours"],
            "cloud_tokens": t["cloud_tokens"], "local_tokens": t["local_in_tokens"] + t["local_out_tokens"]}


def table(rows):
    """The rows as text for the terminal, with a total."""
    head = (f"{'rnd':>3s} {'stage':10s} {'design':10s} {'try':>3s} {'status':10s} {'on':5s} {'wall_s':>7s} "
            f"{'cpu_s':>7s} {'gpu_s':>7s} {'calls':>5s} {'local_tok':>9s} {'cloud_tok':>9s} {'usd':>9s}")
    lines = [head]
    everything = {**_blank(("", "TOTAL", "", 0)), **total(rows)}
    for r in list(rows) + [everything]:
        lines.append(
            f"{str(r['round']):>3s} {r['stage'][:10]:10s} {r['design_id'][:10]:10s} {str(r['launch_no'] or ''):>3s} "
            f"{r['status'][:10]:10s} {r['ran_on'][:5]:5s} {r['wall_s']:7.1f} {r['cpu_hours'] * 3600:7.1f} "
            f"{r['gpu_hours'] * 3600:7.1f} {r['model_calls']:5d} {r['local_in_tokens'] + r['local_out_tokens']:9d} "
            f"{r['cloud_tokens']:9d} {r['usd']:9.5f}")
    return "\n".join(lines)
