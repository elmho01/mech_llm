"""What makes the live view a user interface: start a campaign, answer its questions, send it messages, and read its
console and AuCaM's budget. live_view.py serves it; the page is the second way in, next to the terminal.

It talks to a running campaign only through files in the run folder, so it works the same for one started in a
terminal and one started here:

    <base>/campaigns/live.json   {"pid", "workdir"}: written by run_campaign.py
    <run>/console.txt            everything the campaign prints
    <run>/prompt.json            the question waiting for an answer, if any (session.Keyboard)
    <run>/inbox.jsonl            what was typed here; the campaign reads it like a line typed in its terminal
    <run>/paused                 there while the campaign is paused (session.Keyboard)
    <run>/ledger.csv, budget.json, session.json

A campaign started here is a process of its own: it goes on when live_view.py is closed.
"""
from __future__ import annotations

import datetime
import json
import os
import pathlib
import re
import subprocess
import sys
import threading

from campaign import ledger
from core import llm
from campaign.budget import DEFAULT_LIMITS
from controller.mode_rules import mode_names
from ui.run_flowchart import _json

HERE = pathlib.Path(__file__).resolve().parent.parent
CONSOLE_BYTES = 40_000            # how much of the end of console.txt the page shows
LIMIT_KEYS = ("usd", "cpu_hours", "gpu_hours", "cloud_tokens", "local_tokens")
# a line of ledger.table(): its header, a row (round, stage) or the total
LEDGER_LINE = re.compile(r"\s*(rnd\s+stage\b|\d*\s+(design|setup|solve|controller|planner|plan|evolution|TOTAL)\b)")


def without_ledger(console):
    """The console as the page shows it: without the ledger tables the campaign prints for the terminal."""
    out, in_table = [], False
    for line in console.split("\n"):
        if "AuCaM's ledger" in line:
            in_table = True
        elif line.startswith("charged against the limits:"):
            in_table = False
        elif not (in_table and LEDGER_LINE.match(line)):
            in_table = False
            out.append(line)
    return "\n".join(out)


def session_of(run_dir):
    """The session folder of a run folder: a round's run.json names it, else the folder is it."""
    info = _json(pathlib.Path(run_dir) / "run.json")
    if isinstance(info, dict) and info.get("session") and pathlib.Path(info["session"]).is_dir():
        return pathlib.Path(info["session"])
    return pathlib.Path(run_dir)


def round_of(session):
    """The folder of the session's newest round (the session folder itself for a single round, or before one)."""
    found = list(session.glob("events.txt")) + list(session.glob("round_*/events.txt"))
    try:
        return max(found, key=lambda p: p.stat().st_mtime).parent if found else session
    except OSError:
        return session


def _touched(session):
    """When the campaign of a session folder last wrote something."""
    times = [0.0]
    for p in (session / "console.txt", round_of(session) / "events.txt"):
        try:
            times.append(p.stat().st_mtime)
        except OSError:
            pass
    return max(times)


class Control:
    def __init__(self, base="runs"):
        self.base = pathlib.Path(base).resolve()
        self.proc = self.launched = None          # the campaign started here, and its folder
        self.lock = threading.Lock()

    # ---- which campaign ----
    def _live(self):
        """(folder, running) of the campaign run_campaign.py announced last, or (None, False)."""
        info = _json(self.base / "campaigns" / "live.json")
        if not isinstance(info, dict) or not info.get("workdir"):
            return None, False
        try:
            args = pathlib.Path(f"/proc/{int(info['pid'])}/cmdline").read_bytes().split(b"\0")
            running = any(a.endswith(b"run_campaign.py") for a in args)
        except (OSError, ValueError, KeyError, TypeError):
            running = False
        folder = pathlib.Path(info["workdir"])
        return (folder, running) if folder.is_dir() else (None, False)

    def _mine_running(self):
        return self.proc is not None and self.proc.poll() is None

    def session(self, newest=None):
        """The session folder to show: a running campaign, else whichever wrote last. newest: the newest run folder
        under the base (live_view.newest_run)."""
        if self._mine_running():
            return self.launched
        live, running = self._live()
        if running:
            return live
        found = [s for s in (self.launched, live, session_of(newest) if newest else None) if s is not None]
        return max(found, key=_touched) if found else None

    def running(self, session):
        """Is the campaign of this session folder running?"""
        if session is None:
            return False
        if self._mine_running() and self.launched == session:
            return True
        live, running = self._live()
        return running and live is not None and live.resolve() == session.resolve()

    # ---- what the page shows ----
    def state(self, session):
        if session is None:
            return {"session": None, "running": False, "console": "", "prompt": None, "budget": []}
        running = self.running(session)
        try:
            with open(session / "console.txt", "rb") as f:
                f.seek(max(0, os.fstat(f.fileno()).st_size - CONSOLE_BYTES))
                console = f.read().decode("utf-8", "replace")
        except OSError:
            console = ""
        prompt = _json(session / "prompt.json") if running else None
        rows = ledger.read(session)
        return {"session": str(session), "running": running, "console": without_ledger(console),
                "prompt": (prompt or {}).get("question"), "asked": (prompt or {}).get("asked"),
                "budget": self._budget(session, rows),
                "paused": running and (session / "paused").exists(),
                "session_end": (_json(session / "session.json") or {}).get("end_reason") or None}

    def _budget(self, session, rows):
        """One bar per dimension, from AuCaM's campaign totals (budget.json)."""
        view = _json(session / "budget.json")
        if not isinstance(view, dict):
            return []
        limits, spent = view.get("limits") or {}, view.get("spent") or {}
        held = view.get("in_flight") or {}
        shown = [k for k in LIMIT_KEYS if limits.get(k)] or [k for k in ("usd", "cpu_hours", "gpu_hours")]
        used = ledger.total(rows) if rows else {}
        return [{"key": k, "limit": limits.get(k), "spent": spent.get(k, used.get(k, 0)) or 0,
                 "in_flight": held.get(k, 0) or 0} for k in shown]

    @staticmethod
    def options():
        """What the launch form offers."""
        return {"modes": list(mode_names()), "profiles": list(llm.config()["profiles"]),
                "spending": DEFAULT_LIMITS}

    # ---- what the page does ----
    def launch(self, data):
        """Start run_campaign.py from the form. Returns (True, run folder) or (False, why not)."""
        with self.lock:
            _, running = self._live()
            if self._mine_running() or running:
                return False, "a campaign is already running: stop it first"
            try:
                args = self._arguments(data)
            except (ValueError, TypeError, KeyError) as e:
                return False, str(e)
            stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
            folder = self.base / "campaigns" / stamp
            folder.mkdir(parents=True, exist_ok=True)
            request = args.pop()
            cmd = [sys.executable, "-u", str(HERE / "run_campaign.py"), "--ui", "--workdir", str(folder), *args,
                   "--", request]
            try:
                with open(folder / "console.txt", "ab") as out:
                    self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                                 start_new_session=True)
            except OSError as e:
                return False, f"could not start run_campaign.py: {e}"
            self.launched = folder
            return True, str(folder)

    def _arguments(self, data):
        """The command line options of the form's fields, checked; the request is the last item."""
        request = str(data.get("request") or "").strip()
        if not request:
            raise ValueError("type a design request first")
        mode = str(data.get("mode") or "llm")
        if mode not in mode_names():
            raise ValueError(f"mode is one of {', '.join(mode_names())}")
        args = ["--mode", mode]
        for key, flag in (("n", "-n"), ("rounds", "--rounds"), ("goal", "--goal")):
            text = str(data.get(key) or "").strip()
            if text:
                if not text.isdigit() or int(text) < 1:
                    raise ValueError(f"{key} must be a whole number of 1 or more")
                args += [flag, text]
        spending = str(data.get("spending") or "").strip()
        if spending:
            try:
                limits = json.loads(spending)
            except ValueError:
                raise ValueError('spending must be JSON, for example {"usd": 0.05, "cpu_hours": 1}') from None
            if (not isinstance(limits, dict) or not limits or set(limits) - set(LIMIT_KEYS)
                    or not all(isinstance(v, (int, float)) and v > 0 for v in limits.values())):
                raise ValueError(f"spending holds positive numbers under: {', '.join(LIMIT_KEYS)}")
            args += ["--spending", json.dumps(limits)]
        profile = str(data.get("profile") or "")
        if profile:
            if profile not in llm.config()["profiles"]:
                raise ValueError("unknown profile")
            args += ["--profile", profile]
        args += [flag for key, flag in (("yes", "--yes"), ("active", "--active")) if data.get(key)]
        return args + [request]

    def send(self, session, text):
        """One line for the running campaign, as if typed in its terminal."""
        if not self.running(session):
            return False, "no campaign is running here"
        with self.lock, open(session / "inbox.jsonl", "a") as f:
            f.write(json.dumps({"text": str(text)[:4000]}) + "\n")
        return True, "sent"
