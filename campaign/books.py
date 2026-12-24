"""The money: what a session may spend, and what AuCaM charged it.

Ledger   one row per stage, in <session folder>/ledger.csv
Budget   the limits of one round against what AuCaM says is spent, for the controller

AuCaM is the only budget tracker. Every stage and every model call of a round is an AuCaM workflow; AuCaM charges it and
hands the controller a WorkflowResult, which Ledger.file() puts on its row. Only the plan and evolution calls between
rounds run outside AuCaM: they are counted by meter.py and booked with Ledger.book().

The rows
  design, setup or solve of a design     the stage and the model calls it asked for, together
  "controller", "planner"                those models' calls during a round
  "plan", "evolution"                    the calls between rounds, on the round they prepare
cpu_hours, gpu_hours and usd are what AuCaM charged; tokens are what the calls reported.

A limit is a dict such as {"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}. It may also hold
cloud_tokens and local_tokens.
"""
import csv
import json
import os
import pathlib
import threading

from campaign import calls

DEFAULT_LIMITS = {"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}      # when --spending is not given and one is needed
NEAR_LIMIT = 0.98       # a limit counts as used up at this share of it

LEDGER_FILE, BUDGET_FILE = "ledger.csv", "budget.json"
STAGE_ROWS = ("design", "setup", "solve")
KEY = ("round", "stage", "design_id", "launch_no")
NUMBERS = {"wall_s": float, "cpu_hours": float, "gpu_hours": float, "model_calls": int, "local_in_tokens": int,
           "local_out_tokens": int, "cloud_tokens": int, "usd": float}
COLUMNS = KEY + ("status",) + tuple(NUMBERS) + ("note",)


# ---------------- the limits ----------------
def limits_from_option(text, needs_budget):
    """The --spending JSON; else the default limits when the run needs a budget; else None."""
    if text:
        return json.loads(text)
    return dict(DEFAULT_LIMITS) if needs_budget else None


def used_up(limits, spent):
    return any(spent.get(k, 0) >= NEAR_LIMIT * v for k, v in (limits or {}).items() if v)


def round_share(limits, spent, rounds_left, split, reserve_usd):
    """The limits of the next round: what is left (divided by rounds_left when `split`), with the reserve for the calls
    between rounds taken off the dollars first. None without limits."""
    if not limits:
        return None
    share = {}
    for k, limit in limits.items():
        if not limit:
            share[k] = limit
            continue
        left = max(0.0, limit - spent.get(k, 0))
        if k == "usd" and rounds_left > 1:
            left -= min(reserve_usd, left / 2)
        share[k] = left / rounds_left if split else left
    return share


class Budget:
    """The limits of one round, and what AuCaM has charged it."""

    def __init__(self, limits, round_no=1):
        self.limits = dict(limits or {})
        self.round = round_no
        self.ledger = None                  # the session's Ledger, set by aucam_run.run_round
        self.spent = {}

    def observe(self, view):
        """Take obs["budget"] of an AuCaM poll."""
        if view is None:
            return
        self.spent = dict(view.get("spent") or {})
        if self.ledger is not None:
            self.ledger.save_budget(view)

    def has_room(self):
        """Room for one more launch or model call."""
        return not used_up(self.limits, self.spent)

    def snapshot(self):
        """What the controller model is shown about the budget."""
        rows = self.ledger.rows(round=self.round, stage="controller") if self.ledger is not None else []
        return {"spending": self.limits,
                "spent": {k: round(self.spent.get(k, 0), 4) for k in self.limits},
                "remaining_fraction": {k: round(max(0.0, 1 - self.spent.get(k, 0) / v), 3)
                                       for k, v in self.limits.items() if v},
                "controller_usd": round(sum(r["usd"] for r in rows), 5)}


# ---------------- the ledger ----------------
def _blank(key):
    return {**dict(zip(KEY, key)), "status": "", **{k: t(0) for k, t in NUMBERS.items()}, "note": ""}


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

    def file(self, result, cancel_note=""):
        """Put an AuCaM WorkflowResult on the row its workflow named. cancel_note: why AuCaM cancelled it, if it did."""
        score = result.final_score if isinstance(result.final_score, dict) else {}
        if not score.get("row"):
            return
        key, spent, said = tuple(score["row"]), result.spent or {}, result.final_metrics or {}
        with self._lock:
            row = self._rows.setdefault(key, _blank(key))
            row["cpu_hours"] += spent.get("cpu_hours") or 0.0
            row["gpu_hours"] += spent.get("gpu_hours") or 0.0
            row["usd"] += spent.get("usd", said.get("usd")) or 0.0      # AuCaM charges usd only when it is limited
            if result.workflow_type in (calls.LOCAL_CALL, calls.CLOUD_CALL):
                self._add_call(row, result, said)
            else:
                status = score.get("status")
                if status == "running":           # no stage record: AuCaM cancelled it, or it crashed
                    status = "cancelled" if result.returncode == -1 else "crashed"
                row["wall_s"] += result.wall_time_s or 0.0
                row["status"] = status or row["status"]
                row["note"] = cancel_note or score.get("reason") or row["note"]
            self._save()

    @staticmethod
    def _add_call(row, result, said):
        """A model call: on the row of the stage that asked for it, or on the controller's or planner's."""
        row["model_calls"] += 1
        row["cloud_tokens"] += int(said.get("cloud_tokens") or 0)
        if result.workflow_type == calls.LOCAL_CALL:
            row["local_in_tokens"] += int(said.get("input_tokens") or 0)
            row["local_out_tokens"] += int(said.get("output_tokens") or 0)
        if result.returncode != 0:
            row["note"] = row["note"] or "a model call was cut off or failed"
        if row["stage"] not in STAGE_ROWS:
            row["status"] = row["status"] or "ok"
            row["wall_s"] += result.wall_time_s or 0.0

    def book(self, key, used, wall_s):
        """Add what the model calls between rounds used (meter.py) to the row `key`."""
        with self._lock:
            row = self._rows.setdefault(tuple(key), _blank(tuple(key)))
            row["usd"] += used["usd"]
            row["cloud_tokens"] += used["cloud_tokens"]
            row["gpu_hours"] += used["local_s"] / 3600
            row["model_calls"] += used["calls"]
            if used["local_tokens"]:
                row["local_in_tokens"] += used["input_tokens"]
                row["local_out_tokens"] += used["output_tokens"]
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

    def save_budget(self, view):
        """Keep AuCaM's totals of the running round (obs["budget"]) on disk for the live view."""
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
    lines = [f"{'rnd':>3s} {'stage':10s} {'design':10s} {'try':>3s} {'status':10s} {'wall_s':>7s} {'cpu_s':>7s} "
             f"{'gpu_s':>7s} {'calls':>5s} {'local_tok':>9s} {'cloud_tok':>9s} {'usd':>9s}"]
    everything = {**_blank(("", "TOTAL", "", 0)), **total(rows)}
    for r in list(rows) + [everything]:
        lines.append(
            f"{str(r['round']):>3s} {r['stage'][:10]:10s} {r['design_id'][:10]:10s} {str(r['launch_no'] or ''):>3s} "
            f"{r['status'][:10]:10s} {r['wall_s']:7.1f} {r['cpu_hours'] * 3600:7.1f} {r['gpu_hours'] * 3600:7.1f} "
            f"{r['model_calls']:5d} {r['local_in_tokens'] + r['local_out_tokens']:9d} {r['cloud_tokens']:9d} "
            f"{r['usd']:9.5f}")
    return "\n".join(lines)
