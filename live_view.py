"""Live view of a campaign in the browser: one row per design, one tile per step, new tiles added on the right.

    python live_view.py                       follow the newest run under runs/ (start it before or during a run)
    python live_view.py RUN_FOLDER            show one run (the folder given to run_campaign as workdir)
    python live_view.py --port 8800           default port 8765

Then open http://localhost:8765. Click a tile for its error, reason, settings or picture.

It reads what the campaign already writes (events.txt, decisions.jsonl, <design>/job.json,
<design>/stages/NN_*.json, <design>/result.json and each solve's folder) and does not change any of it.
Standard library only, except for the result pictures.

Under the board, a scrolling strip shows each face selection and each simulation as it arrives. When the run is
over, the strip holds only the final simulation of each design that meets every limit, best first (scoring.py's
ranking). The simulation pictures are drawn here, at low priority, by harnesses/result_harness.py (numpy and matplotlib, so start this with the
python the campaign uses) and saved as result.png in the solve's folder.

The graphs at the top show CPU and GPU use now (resource_monitor.py): campaign, local model, everything else,
and the card's power draw.

The budget row under the header shows what the campaign has used of each limit in its spending cap (cloud dollars,
CPU hours, GPU hours, ...), as the ledger has it, and updates every second. Where the limits come from, first
found wins:
  1. the run's run.json (exec_campaign writes them there)
  2. the campaign itself, while it runs: run_campaign.py's command line (/proc/<campaign.pid>/cmdline), its
     --spending, else the default limits (budget.DEFAULT_LIMITS) when its mode has a cloud controller
  3. live_view --spending default | JSON, for a finished run that saved none
  4. assumed: the default limits, when the run's mode (from its run id) has a cloud controller
The note under the bars says which one it was. A step that is still running counts
when it finishes. Each design's row also shows the local tokens its finished steps used. Local tokens are not limited.

Colours: teal worked or meets every limit, amber near miss, red failed or far off, blue running now,
purple a controller decision, gray waiting, cancelled or discarded.
Badge: what the step ran on: GPU (local model, or the linear solve; its meshing and assembly are on the CPU),
CPU (CalculiX, a solve that never reached the GPU, or a coded rule) or cloud (the cloud model).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import ledger
from resource_monitor import Monitor
from run_flowchart import NEAR, _design_dirs, _json, _limits, _outcome, _short_error, _stage_records
from runner import run_harness
from scoring import Design, Objective, default_limits, score_designs

STAGE_OF = {"CAD creation": "design", "face selection": "setup", "simulation": "solve"}
NAMES = {"design": "Design attempt", "setup": "Face selection", "solve": "Simulation"}
WORDS = "(CAD creation|face selection|simulation)"

LINE = re.compile(r"^\[\s*([\d.]+)s\] (.*)$")
QUEUED = re.compile(r"^queued (\S+) for CAD creation(?: \(([^)]*)\))?")
STARTED = re.compile(rf"^AuCaM: started (\S+) on {WORDS}(?: \(try (\d+)\))?(?: \((coarse|medium|fine) fidelity)?")
MOVED = re.compile(rf"^(?:moved (\S+) to|sent (\S+) back to) {WORDS}")
REFINE = re.compile(r"^re-running (\S+) on simulation")
CLOSED = re.compile(r"^(?:finished|stopped|dropped) ([^\s:]+)")
ASKED = re.compile(r"^LLM: asked the cloud model \(call (\d+)\) about (.*)$")
ABOUT_DESIGN = re.compile(rf"^(\S+): {WORDS} ")
ANSWERED = re.compile(r"^LLM: (?:answered )?call (\d+) ")
COST = re.compile(r"^LLM: answered call .*\$([\d.]+)\)")
OVER = re.compile(r"^AuCaM: campaign over \(([^;)]*).*?(?:cloud \$([\d.]+))?\)?$")


# ---------------- reading the run folder ----------------
def newest_run(base="runs"):
    """The folder with the most recently written events.txt under `base`, or None."""
    base = pathlib.Path(base)
    found = []
    for depth in range(5):
        found += base.glob("*/" * depth + "events.txt")
    try:
        return max(found, key=lambda p: p.stat().st_mtime).parent if found else None
    except OSError:
        return None


def read_events(run_dir):
    """What events.txt says is going on now, which the record files do not show."""
    s = {"order": [], "origin": {}, "running": {}, "started": {}, "waiting": {}, "deciding": {}, "busy": {},
         "usd": 0.0, "status": "running", "end": None, "last": 0.0, "log": [], "mtime": None}
    path = run_dir / "events.txt"
    try:
        text = path.read_text()
        s["mtime"] = path.stat().st_mtime
    except OSError:
        return s
    for raw in text.splitlines():
        m = LINE.match(raw)
        if not m:
            continue
        at, line = float(m.group(1)), m.group(2)
        s["last"] = at
        s["log"].append(raw)
        if q := QUEUED.match(line):
            did = q.group(1)
            if did not in s["order"]:
                s["order"].append(did)
            if q.group(2):
                s["origin"][did] = q.group(2)
            s["waiting"][did] = "design"
        elif q := STARTED.match(line):
            did, stage = q.group(1), STAGE_OF[q.group(2)]
            s["waiting"].pop(did, None)
            s["deciding"] = {k: v for k, v in s["deciding"].items() if v != did}
            s["running"][did] = {"stage": stage, "launch_no": int(q.group(3) or 1), "at": at, "fidelity": q.group(4),
                                 "cpu": "CalculiX on CPU" in line}
            s["started"][(did, stage, int(q.group(3) or 1))] = at
        elif q := MOVED.match(line):
            s["waiting"][q.group(1) or q.group(2)] = STAGE_OF[q.group(3)]
        elif q := REFINE.match(line):
            s["waiting"][q.group(1)] = "solve"
        elif q := CLOSED.match(line):               # a design that ended takes no pending decision with it
            s["waiting"].pop(q.group(1), None)
            s["deciding"] = {k: v for k, v in s["deciding"].items() if v != q.group(1)}
        elif q := ASKED.match(line):
            about = ABOUT_DESIGN.match(q.group(2))
            if about:
                s["deciding"][q.group(1)] = about.group(1)
            else:
                s["busy"][q.group(1)] = q.group(2)
        elif q := ANSWERED.match(line):
            s["deciding"].pop(q.group(1), None)
            s["busy"].pop(q.group(1), None)
            if c := COST.match(line):
                s["usd"] += float(c.group(1))
        elif line.startswith("Campaign ends"):
            s["status"], s["end"] = "ending", line
            s["waiting"], s["deciding"], s["busy"] = {}, {}, {}
        elif q := OVER.match(line):
            s["status"] = "over"
            s["end"] = s["end"] or f"AuCaM: {q.group(1)}"
            if q.group(2):
                s["usd"] = float(q.group(2))
            s["running"], s["waiting"], s["deciding"], s["busy"] = {}, {}, {}, {}
    return s


def read_decisions(run_dir):
    rows = []
    try:
        lines = (run_dir / "decisions.jsonl").read_text().splitlines()
    except OSError:
        return rows
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:                      # a row still being written
            continue
    return rows


# ---------------- tiles ----------------
def tile(key, colour, title, sub="", detail=None, image=None, at=0.0, when="", res=""):
    detail = {k: v for k, v in (detail or {}).items() if v not in (None, "", [], {})}
    return {"key": key, "color": colour, "title": title, "sub": sub, "detail": detail, "image": image, "at": at,
            "when": when, "res": res}


def ran_on(rec):
    """What a finished stage ran on: "GPU", "CPU", "cloud", or "" when it was cancelled before doing any work."""
    spend = rec.get("spend") or {}
    idle = "" if rec.get("status") == "cancelled" else None
    if rec.get("stage") == "solve":
        if any("solved with CalculiX instead" in w for w in rec.get("warnings") or []):
            return "CPU"
        if spend.get("gpu_s"):                       # only the GPU solver reports GPU time
            return "GPU"
        return "CPU" if idle is None else idle
    if spend.get("local_tokens"):
        return "GPU"
    if spend.get("cloud_tokens"):
        return "cloud"
    return "GPU" if idle is None else idle


def stamp(epoch, into_run):
    """When a stage started: the clock time, and the seconds into the run as events.txt shows them."""
    clock = time.strftime("%H:%M:%S", time.localtime(epoch)) if epoch else ""
    if into_run is None:
        return clock
    return f"{clock} (+{into_run:.1f}s)".strip()


def grade(metrics, limits):
    """(colour, word) of one solve against the limits, as run_flowchart colours an outcome."""
    try:
        disp, mass, sf = (float(metrics[k]) for k in ("max_disp_mm", "mass_g", "safety_factor"))
    except (KeyError, TypeError, ValueError):
        return "gray", "no metrics"
    if not limits:
        return "gray", "no limits"
    miss = (max(0.0, disp - limits["max_disp_mm"]) / limits["max_disp_mm"]
            + max(0.0, mass - limits["max_mass_g"]) / limits["max_mass_g"]
            + max(0.0, limits["min_safety_factor"] - sf) / limits["min_safety_factor"])
    if miss <= 1e-6:
        return "teal", "meets limits"
    return ("amber", "near miss") if miss <= NEAR else ("red", "far off")


def picture(run_dir, path):
    """The path of a drawn picture relative to the run folder, or None."""
    if not path:
        return None
    try:
        p = pathlib.Path(path).resolve()
        return str(p.relative_to(run_dir.resolve())) if p.is_file() else None
    except (OSError, ValueError):
        return None


def review_steps(design_dir):
    """tryN folder name -> its cad_review.json (cad_review.py), for every launch of this design that has one."""
    out = {}
    for p in sorted(design_dir.glob("try*/cad_review.json")):
        data = _json(p)
        if isinstance(data, dict):
            out[p.parent.name] = data
    return out


def review_seconds(data):
    """Wall time of the review's looks and rebuilds, which the design stage's own seconds include."""
    return sum(max(0.0, (s.get("t1") or 0) - (s.get("t0") or 0)) for s in data.get("steps") or [])


def review_tiles(run_dir, did, name, data, launch):
    """One tile per picture review (cloud) and per redesign (GPU) of one design launch, in the order they ran."""
    tiles = []
    kept = data.get("kept") if not data.get("running") else None
    for st in data.get("steps") or []:
        at = st.get("t0") or 0.0
        secs = max(0.0, (st.get("t1") or 0.0) - at)
        common = {"started": stamp(at, None), "time": f"{secs:.1f} s", "design launch": launch}
        if st.get("kind") == "rebuild":
            k = st.get("k", 1)
            ok = st.get("status") == "success"
            detail = dict(common, status=st.get("status"),
                          **{"carried on to setup": "yes" if kept == f"rebuild{k}" else None})
            tiles.append(tile(f"{did}/{name}/rebuild{k}", "teal" if ok else "red", f"Redesign {k}",
                              "rebuilt" if ok else "failed at the CAD gate", detail, at=at,
                              when=common["started"], res="GPU"))
            continue
        k = st.get("look", 0)
        if "error" in st:
            colour, sub = "red", "review failed"
        else:
            flags = (["model: fix"] if st.get("verdict") == "fix" else []) + (
                ["box check flagged"] if st.get("code_flagged") else [])
            colour, sub = ("amber", " + ".join(flags)) if flags else ("teal", "ok")
        detail = dict(common, verdict=st.get("verdict"), summary=st.get("summary"), issues=st.get("issues"),
                      **{"box check flagged": st.get("code_flagged") or None,
                         "overshoot mm": st.get("overshoot_mm"), "error": st.get("error"),
                         "carried on to setup": "yes" if kept == ("original" if k == 0 else f"rebuild{k}") else None})
        tiles.append(tile(f"{did}/{name}/look{k}", colour, f"CAD review {k + 1}", sub, detail,
                          picture(run_dir, st.get("image")), at, common["started"], "cloud"))
    return tiles


def stage_tile(run_dir, did, index, rec, limits, started, review_s=0.0):
    stage, status = rec.get("stage"), rec.get("status")
    when = stamp(rec.get("started_at"), started.get((did, stage, rec.get("launch_no", 1))))
    secs = max(0.0, sum((rec.get("seconds") or {}).values()) - review_s)    # the review has tiles of its own
    title = f"{NAMES.get(stage, stage)} {rec.get('launch_no', 1)}"
    if stage == "solve" and rec.get("fidelity"):
        title += f" ({rec['fidelity']})"
    metrics = (rec.get("result") or {}).get("metrics") or {}
    if status == "cancelled":
        colour, sub = "gray", "cancelled"
    elif status != "success":
        colour, sub = "red", _short_error(rec)
    elif stage == "design":
        geo = rec.get("geometry") or {}
        colour, sub = "teal", f"built, {geo['n_faces']} faces" if geo.get("n_faces") else "built"
    elif stage == "setup":
        ch = rec.get("choice") or {}
        colour = "teal"
        sub = (f"support {','.join(map(str, ch.get('support_faces', [])))} / "
               f"load {','.join(map(str, ch.get('load_faces', [])))}")
    else:
        colour, word = grade(metrics, limits)
        sub = word
        if all(metrics.get(k) is not None for k in ("max_disp_mm", "mass_g", "safety_factor")):
            sub = (f"{word}: {metrics['max_disp_mm']:.3g} mm, {metrics['mass_g']:.0f} g, "
                   f"SF {metrics['safety_factor']:.2f}")
    detail = {"started": when, "time": f"{secs:.1f} s", "local tokens": (rec.get("spend") or {}).get("local_tokens"),
              "error": rec.get("error"),
              "given a hint": rec.get("hint_given") or None,
              "metrics": {k: v for k, v in metrics.items() if v is not None},
              "faces": rec.get("choice"), "mesh": rec.get("mesh"), "warnings": rec.get("warnings"),
              "settings": rec.get("settings")}
    return tile(f"{did}/{index}", colour, title, sub, detail, picture(run_dir, rec.get("view_path")),
                rec.get("started_at") or 0.0, when, ran_on(rec))


def decision_tiles(rows):
    """(design_id -> tiles, discarded ids). Routine moves to the next stage get no tile."""
    out, discarded = {}, set()

    def add(did, n, at, title, sub, detail, colour="purple"):
        if did:
            res = "cloud" if title.startswith("LLM:") else "CPU" if title.startswith(("Rules:", "Controller:")) else ""
            out.setdefault(did, []).append(tile(f"{did}/d{n}", colour, title, sub, detail, at=at, res=res))

    for n, row in enumerate(rows):
        did, act, at = row.get("design_id"), row.get("action") or {}, row.get("ts") or 0.0
        decider = str(row.get("decider") or "")
        if decider == "crash":
            add(did, n, at, "Crashed", "workflow error", {"error": act.get("why")}, "red")
            continue
        if "applied" in row:
            for i, a in enumerate(row.get("applied") or []):
                kind = a.get("action")
                target = a.get("design_id") or did
                if kind == "cancel":
                    discarded.add(target)
                title = {"keep": "LLM: keep", "cancel": "LLM: discard", "refine": "LLM: refine",
                         "rerun": f"LLM: redo {a.get('from_stage')}"}.get(kind)
                if title:                       # variants show as their own row
                    add(target, f"{n}.{i}", at, title, a.get("why") or "",
                        {"why": a.get("why"), "advice": a.get("advice"), "settings": a.get("settings")})
            if not row.get("applied") and row.get("after"):
                title = "LLM unavailable" if decider.startswith("fallback") else "LLM: no action"
                add(did, n, at, title, act.get("why") or "", {"why": act.get("why"), "error": row.get("error")})
        elif act.get("kind") in ("rerun", "stop"):
            who = "Rules" if decider == "rules" else "Controller"
            what = f"redo {act.get('stage')}" if act["kind"] == "rerun" else "stop"
            add(did, n, at, f"{who}: {what}", act.get("why") or "", {"why": act.get("why")})
    return out, discarded


# ---------------- pictures and results ----------------
class Painter:
    """Draws the simulation pictures, one at a time, in the background."""

    def __init__(self):
        self.queue, self.errors, self.drawing = [], {}, None
        self.lock = threading.Lock()
        self.wake = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def want(self, folder, title, first=False):
        """None when folder/result.png exists. Otherwise asks for it and says why it is not there yet."""
        if (folder / "result.png").is_file():
            return None
        with self.lock:
            if folder in self.errors:
                return "could not draw: " + self.errors[folder]
            if folder != self.drawing:
                if all(f != folder for f, _ in self.queue):
                    self.queue.append((folder, title))
                if first:                                    # a final result goes next
                    self.queue.sort(key=lambda job: job[0] != folder)
        self.wake.set()
        return "drawing..."

    def _loop(self):
        while True:
            with self.lock:
                job = self.queue.pop(0) if self.queue else None
                self.drawing = job[0] if job else None
            if job is None:
                self.wake.wait(1)
                self.wake.clear()
                continue
            folder, title = job
            try:
                with tempfile.TemporaryDirectory() as d:
                    spec = pathlib.Path(d) / "result_view.json"
                    spec.write_text(json.dumps({"folder": str(folder), "out_path": str(folder / "result.png"),
                                                "title": title}))
                    r = run_harness("result", [spec], 300, book=False)
                error = None if r["ok"] else r["error"].strip().splitlines()[-1][:200]
            except Exception as e:
                error = repr(e)[:200]
            if error:
                with self.lock:
                    self.errors[folder] = error


def solves(design_dir):
    """The successful simulations of one design, oldest first."""
    out = []
    for path in design_dir.glob("*/*/attempt*/sim_record.json"):
        rec = _json(path)
        if not isinstance(rec, dict) or rec.get("status") != "success":
            continue
        m = rec.get("metrics") or {}
        try:
            metrics = {"max_disp_mm": float(m["max_disp_mm"]), "mass_g": float(m["mass_t"]) * 1e6,
                       "safety_factor": float(m["safety_factor"])}
            at = path.stat().st_mtime
        except (KeyError, TypeError, ValueError, OSError):
            continue
        out.append({"folder": path.parent, "at": at, "metrics": metrics,
                    "fidelity": (rec.get("inputs") or {}).get("fidelity") or ""})
    return sorted(out, key=lambda s: s["at"])


def numbers(m):
    return f"{m['max_disp_mm']:.3g} mm, {m['mass_g']:.0f} g, SF {m['safety_factor']:.2f}"


def drawn(run_dir, painter, did, solve, first=False):
    """(relative path of the simulation's picture or None, why not)."""
    note = painter.want(solve["folder"], f"{did}, {solve['fidelity']} mesh: {numbers(solve['metrics'])}",
                        first) if painter else "no picture"
    return (None, note) if note else (picture(run_dir, solve["folder"] / "result.png"), None)


def run_pictures(run_dir, painter, did, stages, sims, limits):
    """One design's cards for the scrolling strip."""
    out = []
    for i, rec in enumerate(stages):
        image = picture(run_dir, rec.get("view_path")) if rec.get("stage") == "setup" else None
        if image:
            ok = rec.get("status") == "success"
            out.append({"key": f"{did}/faces{i}", "image": image, "note": None, "color": "teal" if ok else "red",
                        "title": f"{did}: face selection {rec.get('launch_no', 1)}",
                        "sub": "accepted" if ok else _short_error(rec),
                        "at": rec.get("ended_at") or rec.get("started_at") or 0.0})
    for s in sims:
        image, note = drawn(run_dir, painter, did, s)
        colour, word = grade(s["metrics"], limits)
        out.append({"key": f"{did}/{s['folder'].parent.name}/{s['folder'].name}", "image": image, "note": note,
                    "color": colour, "title": f"{did}: simulation ({s['fidelity']})",
                    "sub": f"{word}: {numbers(s['metrics'])}", "at": s["at"]})
    return out


def final_pictures(run_dir, painter, found, limits, discarded):
    """The strip once the run is over: the final simulation of each design that meets every limit, best first
    (scoring.py's ranking by the request's priorities). Nothing else."""
    if not limits:
        return []
    picks, weights = {}, None
    for did, sims in found.items():
        if did in discarded or not sims:
            continue
        final = (_json(run_dir / did / "result.json") or {}).get("metrics") or {}
        same = [s for s in sims if s["metrics"]["max_disp_mm"] == final.get("max_disp_mm")]
        picks[did] = (same or sims)[-1]
        weights = weights or ((_json(run_dir / did / "job.json") or {}).get("requirements") or {}).get("priorities")
    weights = weights or {}
    objectives = [Objective(name, "min", float(w)) for name, w in
                  (("mass", weights.get("mass", 1)), ("displacement", weights.get("stiffness", 1))) if float(w) > 0]
    designs = [Design(did, "success", {"mass": s["metrics"]["mass_g"], "displacement": s["metrics"]["max_disp_mm"],
                                       "safety_factor": s["metrics"]["safety_factor"]})
               for did, s in picks.items()]
    ranking = score_designs(designs, objectives or [Objective("mass", "min")],
                            default_limits(limits["max_disp_mm"], limits["max_mass_g"], limits["min_safety_factor"]))
    out = []
    for rank, entry in enumerate((e for e in ranking.entries if e.feasible), start=1):
        did, s = entry.design_id, picks[entry.design_id]
        image, note = drawn(run_dir, painter, did, s, first=True)
        out.append({"key": f"{did}/final", "image": image, "note": note, "color": "teal",
                    "title": f"#{rank} {did} ({s['fidelity']} mesh)", "sub": numbers(s["metrics"])})
    return out


# ---------------- budget ----------------
class UsageTail:
    """What each run has used, summed from the ledger. The ledger is shared by every run and only grows, so it is
    read once and then only what was added since; only the sums are kept."""

    def __init__(self):
        self.lock = threading.Lock()
        self.files = {}                         # path -> [offset, file id, {run_id: totals}]

    def totals(self, path, run_id):
        path = pathlib.Path(path)
        with self.lock:
            try:
                st = path.stat()
            except OSError:
                return None
            entry = self.files.get(path)
            if entry is None or entry[1] != (st.st_dev, st.st_ino) or st.st_size < entry[0]:
                entry = self.files[path] = [0, (st.st_dev, st.st_ino), {}]      # new, replaced or cut: start over
            if st.st_size > entry[0]:
                with open(path, "rb") as f:
                    f.seek(entry[0])
                    chunk = f.read(st.st_size - entry[0])
                end = chunk.rfind(b"\n") + 1                 # a row still being written waits for next time
                for line in chunk[:end].splitlines():
                    try:
                        row = json.loads(line)
                        one = ledger.total([row])
                    except (ValueError, KeyError, TypeError):
                        continue
                    mine = entry[2].setdefault(row.get("run_id"), {})
                    for k, v in one.items():
                        mine[k] = mine.get(k, 0) + v
                entry[0] += end
            return dict(entry[2].get(run_id) or {})


_DERIVED = {}                                   # run folder -> (limits, source), for runs without saved limits


def _campaign_spending(run_dir):
    """(running, --spending text or None) from the command line of the run_campaign.py process that is running
    this run. running is False when there is no such process (the run ended, or it was not started that way)."""
    try:
        pid = int((pathlib.Path(run_dir) / "campaign.pid").read_text())
        args = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
    except (OSError, ValueError):
        return False, None
    if not any(a.endswith("run_campaign.py") for a in args):   # a reused pid, or another entry point
        return False, None
    for i, a in enumerate(args):
        if a == "--spending" and i + 1 < len(args):
            return True, args[i + 1]
        if a.startswith("--spending="):
            return True, a.split("=", 1)[1]
    return True, None


def _mode_of(run_id):
    """The mode name in a run_campaign run id (campaign_<mode>_<MMDD>_<HHMMSS>), or None."""
    parts = re.sub(r"_r\d+$", "", run_id).rsplit("_", 2)       # a session's round ends in _rN
    if len(parts) != 3 or not parts[0].startswith("campaign_"):
        return None
    return parts[0][len("campaign_"):] or None


def derived_limits(run_dir, run_id):
    """(limits, source) for a run whose run.json has no limits: from the running campaign ("campaign"), else
    assumed from its mode ("assumed"), else (None, None). Kept per run folder once found."""
    key = str(pathlib.Path(run_dir).resolve())
    if key in _DERIVED:
        return _DERIVED[key]
    from budget import DEFAULT_LIMITS
    from mode_rules import load_mode
    mode = _mode_of(run_id)
    try:
        cloud = load_mode(mode).cloud_controller if mode else None
    except Exception:                           # a mode renamed or changed since the run
        cloud = None
    running, text = _campaign_spending(run_dir)
    if running and text:
        try:
            found = (json.loads(text), "campaign")
        except ValueError:
            found = (None, None)
    elif running:
        found = (dict(DEFAULT_LIMITS) if cloud else {}, "campaign") if cloud is not None else (None, None)
    else:
        found = (dict(DEFAULT_LIMITS), "assumed") if cloud else (None, None)
    if found[1]:                                # nothing found is asked again: the campaign may not be up yet
        _DERIVED[key] = found
    return found


def budget_state(run_dir, usage, spending=None):
    """The budget row: per dimension what the run used and its limit (none when the run did not save one).
    The sums are what budget.Budget.spent() reads, so the bars match what the campaign enforces.
    spending: limits from live_view --spending, used for a run that saved none and is no longer running."""
    try:
        info = json.loads((pathlib.Path(run_dir) / "run.json").read_text())
        run_id, path = info["run_id"], info.get("ledger") or ledger.path()
    except (OSError, ValueError, KeyError):
        return {"missing": True}
    total = usage.totals(path, run_id)
    if total is None:
        return {"error": f"cannot read the ledger {path}"}
    spent = {"usd": total.get("usd", 0.0), "cpu_hours": total.get("cpu_core_s", 0.0) / 3600,
             "gpu_hours": total.get("gpu_s", 0.0) / 3600, "cloud_tokens": total.get("cloud_tokens", 0),
             "local_tokens": total.get("local_tokens", 0)}
    source = "run" if "spending" in info else None
    limits = info.get("spending") or {}
    if source is None:
        limits, source = derived_limits(run_dir, run_id)
        if source == "assumed" and spending:    # what you said beats a guess
            limits, source = spending, "option"
        elif source is None and spending:
            limits, source = spending, "option"
    limits = {k: v for k, v in (limits or {}).items() if v}
    shown = list(limits) if limits else ["usd", "cpu_hours", "gpu_hours"]
    planning = (usage.totals(path, f"{run_id}_plan") or {}).get("usd", 0.0)
    return {"items": [{"key": k, "spent": spent.get(k, 0), "limit": limits.get(k)} for k in shown],
            "limited": bool(limits), "known": source is not None, "source": source, "mode": _mode_of(run_id),
            "planning_usd": planning}


# ---------------- the whole picture ----------------
def build_state(run_dir, painter=None, usage=None, spending=None):
    """Everything the page shows. usage: a UsageTail, for the budget row (none without it)."""
    run_dir = pathlib.Path(run_dir)
    ev = read_events(run_dir)
    limits = _limits(run_dir)
    decisions, discarded = decision_tiles(read_decisions(run_dir))
    dirs = {p.name: p for p in _design_dirs(run_dir)}
    ids = ev["order"] + sorted(set(dirs) - set(ev["order"]))
    now = time.time()
    quiet_s = max(0.0, now - ev["mtime"]) if ev["mtime"] else 0.0
    clock = ev["last"] + (quiet_s if ev["status"] != "over" else 0.0)     # seconds since the campaign began
    rows, meets = [], 0
    booked = {"cpu_core_s": 0.0, "gpu_s": 0.0}                           # what the finished steps reported
    shots, found = [], {}
    done = ev["status"] in ("ending", "over")
    for did in ids:
        d = dirs.get(did, run_dir / did)
        stages = _stage_records(d)
        job = _json(d / "job.json") or {}
        tokens = 0
        for r in stages:
            for k in booked:
                booked[k] += (r.get("spend") or {}).get(k) or 0.0
            tokens += (r.get("spend") or {}).get("local_tokens") or 0
        reviews = review_steps(d)
        launches = {pathlib.Path(r.get("try_dir") or "").name: r.get("launch_no", 1) for r in stages
                    if r.get("stage") == "design"}
        live = ev["running"].get(did)
        if live and live["stage"] == "design":          # a design still being reviewed has no record yet
            for name in reviews:
                launches.setdefault(name, live["launch_no"])
        tiles = [stage_tile(run_dir, did, i, r, limits, ev["started"],
                            review_seconds(reviews.get(pathlib.Path(r.get("try_dir") or "").name) or {})
                            if r.get("stage") == "design" else 0.0) for i, r in enumerate(stages)]
        for name, data in reviews.items():
            tiles += review_tiles(run_dir, did, name, data, launches.get(name))
        partial = next((r for r in reviews.values() if r.get("running")), None)
        if (live and live["stage"] == "design" and partial
                and not any(r.get("stage") == "design" and r.get("launch_no") == live["launch_no"] for r in stages)):
            built_at = ev["mtime"] - ev["last"] + live["at"] if ev["mtime"] else None
            tiles.append(tile(f"{did}/built", "teal", f"{NAMES['design']} {live['launch_no']}", "built, under review",
                              when=stamp(built_at, live["at"]), res="GPU", at=built_at or 0.0))
        tiles += decisions.get(did, [])
        found[did] = solves(d)
        if not done:
            shots += run_pictures(run_dir, painter, did, stages, found[did], limits)
        tiles.sort(key=lambda t: t["at"])
        good = [r for r in stages if r.get("stage") == "solve" and r.get("status") == "success"]
        if good and did not in discarded:
            meets += grade((good[-1].get("result") or {}).get("metrics") or {}, limits)[0] == "teal"
        run = ev["running"].get(did)
        if run and any(r.get("stage") == run["stage"] and r.get("launch_no") == run["launch_no"] for r in stages):
            run = None                           # its record is written: finished
        if any(t["title"] == "Crashed" for t in tiles):
            run = None
        if run:
            title = f"{NAMES[run['stage']]} {run['launch_no']}"
            if run["fidelity"] and run["stage"] == "solve":
                title += f" ({run['fidelity']})"
            epoch = ev["mtime"] - ev["last"] + run["at"] if ev["mtime"] else None
            sub, res = f"running, {max(0.0, clock - run['at']):.0f} s", "CPU" if run["cpu"] else "GPU"
            if run["stage"] == "design" and partial:      # the design is built: what runs now is a review or a redesign
                title = partial.get("now") or title
                sub = f"running, {max(0.0, now - (partial.get('now_at') or now)):.0f} s"
                res = "cloud" if title.startswith("CAD review") else "GPU"
            tiles.append(tile(f"{did}/run", "blue", title, sub, when=stamp(epoch, run["at"]), res=res))
        elif did in ev["deciding"].values():
            tiles.append(tile(f"{did}/ask", "purple", "LLM deciding", "waiting for the cloud model", res="cloud"))
            tiles[-1]["pulse"] = True
        elif did in ev["waiting"]:                  # a waiting solve has no device yet
            tiles.append(tile(f"{did}/wait", "gray", NAMES[ev["waiting"][did]], "waiting for a slot",
                              res="" if ev["waiting"][did] == "solve" else "GPU"))
        elif (d / "result.json").exists():
            colour, title, sub = _outcome(d, stages, limits)
            text = f"{title}, {sub}" if sub else title
            if did in discarded:
                colour, head = "gray", "Discarded"
            else:
                head = "Final result"
            res = _json(d / "result.json") or {}
            tiles.append(tile(f"{did}/end", colour, head, text, {"reason": res.get("reason"), "error": res.get("error")}))
            tiles[-1]["final"] = True
        if run:
            tiles[-1]["pulse"] = True
        rows.append({"id": did, "origin": ev["origin"].get(did, ""), "intent": job.get("intent", ""), "tiles": tiles,
                     "tokens": tokens})
    pictures = (final_pictures(run_dir, painter, found, limits, discarded) if done
                else sorted(shots, key=lambda s: s["at"]))
    budget = None
    if usage is not None:
        try:
            budget = budget_state(run_dir, usage, spending)
        except Exception as e:                  # a budget row must never stop the page
            budget = {"error": repr(e)[:300]}
    return {"final": done, "pictures": pictures,
            "run": str(run_dir), "status": ev["status"], "end": ev["end"], "clock": round(clock),
            "quiet": round(quiet_s), "limits": limits, "usd": round(ev["usd"], 4), "meets": meets,
            "busy": list(ev["busy"].values()), "rows": rows, "log": ev["log"][-12:], "booked": booked,
            "budget": budget}


# ---------------- the page ----------------
PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Campaign live view</title>
<style>
 body{margin:0;padding:16px;font:14px Helvetica,Arial,sans-serif;color:#2c2c2a;background:#fff}
 h1{font-size:18px;margin:0 0 4px} .muted{color:#6f6e69;font-size:12px}
 #board{overflow:auto;border:1px solid #e3e1d8;border-radius:8px;margin:12px 0;max-height:62vh}
 .row{display:flex;align-items:stretch;border-bottom:1px solid #eeece4;width:max-content;min-width:100%}
 .label{position:sticky;left:0;z-index:1;background:#fff;width:190px;flex:none;padding:8px 10px;border-right:1px solid #e3e1d8}
 .label b{display:block} .tiles{display:flex;align-items:center;gap:6px;padding:8px}
 .tile small{display:flex;align-items:center;gap:4px;min-height:14px;font-size:11px;white-space:nowrap}
 .tile small em{font-style:normal;opacity:.75}
 .tile small .res{margin-left:auto}
 .res{display:inline-block;font-style:normal;font-weight:bold;font-size:10px;line-height:12px;padding:0 4px;
      border:1px solid #2c2c2a;border-radius:3px;background:#fff;color:#2c2c2a}
 .res.GPU{background:#2c2c2a;color:#fff} .res.cloud{border-style:dashed}
 .tile{width:158px;height:78px;flex:none;box-sizing:border-box;text-align:left;border:1px solid;border-radius:6px;
       padding:5px 8px;font:inherit;cursor:pointer;overflow:hidden}
 .tile b{display:block;font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 .tile span{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;font-size:12px}
 .teal{background:#E1F5EE;border-color:#0F6E56;color:#085041}
 .amber{background:#FAEEDA;border-color:#854F0B;color:#633806}
 .red{background:#FCEBEB;border-color:#A32D2D;color:#791F1F}
 .gray{background:#F1EFE8;border-color:#5F5E5A;color:#444441}
 .blue{background:#E6F1FB;border-color:#185FA5;color:#0C447C}
 .purple{background:#EEEDFE;border-color:#534AB7;color:#3C3489}
 .final{border-width:3px} .selected{outline:2px solid #2c2c2a;outline-offset:1px}
 .pulse{animation:pulse 2s ease-in-out infinite}
 @keyframes pulse{50%{opacity:.5}}
 .key{display:inline-block;border:1px solid;border-radius:4px;padding:1px 8px;margin-right:6px;font-size:12px}
 pre{white-space:pre-wrap;word-break:break-word;font:12px Menlo,Consolas,monospace;margin:4px 0}
 #detail img{max-width:560px;width:100%;border:1px solid #e3e1d8}
 .shot img{display:block;width:100%;background:#fff;cursor:zoom-in;margin-top:4px;border-radius:4px}
 #strip{display:flex;gap:10px;overflow-x:auto;padding-bottom:8px}
 .shot{flex:none;width:460px;margin:0;border:1px solid;border-radius:8px;padding:6px 8px}
 #strip.done .shot{width:720px;max-width:92vw}
 .shot figcaption{font-size:12px} .shot .muted{min-height:20px;margin-top:4px}
 #zoom{display:none;position:fixed;inset:0;z-index:10;background:rgba(0,0,0,.8);overflow:auto;cursor:zoom-out}
 #zoom img{display:block;max-width:96vw;margin:2vh auto;background:#fff}
 #res{margin-top:10px} .panels{display:flex;flex-wrap:wrap;gap:12px;margin-top:4px}
 .panel{flex:1;min-width:260px;max-width:420px;border:1px solid #e3e1d8;border-radius:8px;padding:6px 10px}
 .panel b{font-size:13px} .panel svg{display:block;width:100%;height:70px;margin:4px 0;cursor:crosshair;
      border-bottom:1px solid #c3c2b7}
 .swatch{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px}
 #budget{margin-top:10px;border:1px solid #e3e1d8;border-radius:8px;padding:6px 10px;max-width:1290px}
 #budget .meters{display:flex;flex-wrap:wrap;gap:6px 24px;margin-top:4px}
 .meter{width:250px} .meter .top{display:flex;justify-content:space-between;font-size:12px}
 .meter .bar{position:relative;height:10px;background:#F1EFE8;border-radius:5px;margin:3px 0;overflow:hidden}
 .meter .fill{height:100%;border-radius:5px 0 0 5px;transition:width .5s}
 .meter .fill.teal{background:#0F6E56} .meter .fill.amber{background:#854F0B} .meter .fill.red{background:#A32D2D}
 .meter .mark{position:absolute;top:0;bottom:0;width:2px;background:#2c2c2a;opacity:.5}
</style></head><body>
<h1>Campaign live view</h1>
<div id="head"></div>
<div id="budget" style="display:none"></div>
<div style="margin-top:8px">
 <span class="key teal">worked / meets limits</span><span class="key amber">near miss</span>
 <span class="key red">failed / far off</span><span class="key blue">running</span>
 <span class="key purple">controller</span><span class="key gray">waiting / discarded</span>
</div>
<div class="muted" style="margin-top:6px">Runs on: <i class="res GPU">GPU</i> <i class="res CPU">CPU</i>
 <i class="res cloud">cloud</i>. A GPU simulation still meshes and assembles on the CPU.</div>
<div id="res">
 <div class="muted">Resource use, last 5 minutes:
  <i class="swatch" style="background:#257de0"></i>campaign
  <i class="swatch" style="background:#f47230"></i>local model
  <i class="swatch" style="background:#c3c2b7"></i>everything else</div>
 <div class="panels" id="panels"></div>
 <div class="muted" id="resline" style="margin-top:4px"></div>
</div>
<div id="board"></div>
<div id="picsec" style="display:none">
 <h3 id="pictitle" style="font-size:14px;margin:8px 0"></h3>
 <div id="strip"></div>
</div>
<div id="detail"></div>
<div id="zoom"><img alt=""></div>
<h3 style="font-size:14px">Latest events</h3><pre id="log"></pre>
<script>
let state = null, selected = null, shown = "", count = 0;
const $ = id => document.getElementById(id);
function el(tag, cls, text){ const e = document.createElement(tag); if(cls) e.className = cls;
  if(text !== undefined) e.textContent = text; return e; }

function header(){
  const h = $("head"); h.replaceChildren();
  if(!state.run){ h.append(el("div", "muted", state.message)); return; }
  const L = state.limits;
  let line = state.status.toUpperCase() + " | " + state.clock + " s | " + state.rows.length + " designs | "
           + state.meets + " meeting every limit | controller $" + state.usd.toFixed(4);
  if(state.busy.length) line += " | LLM thinking about " + state.busy.join(", ");
  h.append(el("div", "", line));
  if(L) h.append(el("div", "muted", "Limits: deflection <= " + L.max_disp_mm + " mm, mass <= " + L.max_mass_g
                                    + " g, safety factor >= " + L.min_safety_factor));
  if(state.end) h.append(el("div", "", state.end));
  let where = state.run;
  if(state.status !== "over" && state.quiet > 60) where += "  (no new events for " + state.quiet + " s)";
  h.append(el("div", "muted", where));
}

const money = v => "$" + (v >= 1 ? v.toFixed(2) : v >= 0.01 ? v.toFixed(3) : v.toFixed(4));
const BUDGET = {usd: ["Cloud dollars", money], cpu_hours: ["CPU hours", v => v.toFixed(3) + " h"],
                gpu_hours: ["GPU hours", v => v.toFixed(3) + " h"],
                cloud_tokens: ["Cloud tokens", v => Math.round(v).toLocaleString()],
                local_tokens: ["Local tokens", v => Math.round(v).toLocaleString()]};
const meters = new Map();                       // dimension -> its elements, updated in place
let budgetRun = null;
function budget(){
  const box = $("budget"), B = state.budget;
  box.style.display = B ? "" : "none";
  if(!B) return;
  if(budgetRun !== state.run){ box.replaceChildren(); meters.clear(); budgetRun = state.run; }
  if(B.error || B.missing){
    box.replaceChildren(); meters.clear();
    box.append(el("div", "muted", B.error ? "Budget: " + B.error : "Budget: this run has no run.json (it started "
      + "before that file was written), so its ledger rows cannot be picked out."));
    return;
  }
  if(!box.querySelector(".meters")){
    box.replaceChildren(el("b", "", "Budget used"), el("div", "meters"), el("div", "muted"));
    meters.clear();
  }
  const row = box.querySelector(".meters");
  for(const it of B.items){
    let m = meters.get(it.key);
    if(!m){
      m = {box: el("div", "meter"), name: el("span"), nums: el("span"), bar: el("div", "bar"), fill: el("div", "fill")};
      const top = el("div", "top"); top.append(m.name, m.nums);
      m.bar.append(m.fill); m.box.append(top, m.bar);
      meters.set(it.key, m); row.append(m.box);
    }
    const [name, fmt] = BUDGET[it.key] || [it.key, v => String(v)];
    const share = it.limit ? it.spent / it.limit : null;
    m.name.textContent = name;
    m.nums.textContent = fmt(it.spent) + (it.limit ? " of " + fmt(it.limit) + " (" + (share * 100).toFixed(0) + "%)"
                                                   : " (no limit)");
    m.fill.style.width = (share === null ? 0 : Math.min(100, share * 100)) + "%";
    m.fill.className = "fill " + (share >= 0.9 ? "red" : share >= 0.7 ? "amber" : "teal");
  }
  const notes = [];
  if(!B.limited) notes.push(B.known ? "this run had no spending cap" : "this run did not save its limits (it started "
                                      + "before they were written), so there are no bars");
  else notes.push("the campaign stops launching work at 98% of any limit");
  if(B.source === "campaign") notes.push("limits read from the running campaign's command line (this run did not "
                                         + "save them)");
  if(B.source === "option") notes.push("limits from live_view --spending: this run did not save its own");
  if(B.source === "assumed") notes.push("this run did not save its limits: these are run_campaign's defaults for a "
                                        + (B.mode || "cloud") + " run. If it was started with --spending they may "
                                        + "differ: restart live_view with the same --spending");
  if(B.planning_usd) notes.push("planning before the campaign cost " + money(B.planning_usd) + " more, not counted "
                                + "against the cap");
  notes.push("from the ledger: a step still running counts when it finishes");
  box.lastChild.textContent = notes.join(" | ");
}

function board(){
  const b = $("board"), left = b.scrollLeft, top = b.scrollTop;
  const atEnd = b.scrollWidth - b.clientWidth - left < 20;
  b.replaceChildren();
  let n = 0;
  for(const row of (state.rows || [])){
    const r = el("div", "row"), label = el("div", "label"), tiles = el("div", "tiles");
    label.append(el("b", "", row.id));
    if(row.origin) label.append(el("div", "muted", row.origin));
    if(row.intent) label.append(el("div", "muted", row.intent));
    if(row.tokens) label.append(el("div", "muted", row.tokens.toLocaleString() + " local tokens"));
    for(const t of row.tiles){
      n++;
      const btn = el("button", "tile " + t.color + (t.final ? " final" : "") + (t.pulse ? " pulse" : "")
                               + (t.key === selected ? " selected" : ""));
      if(t.pulse) btn.style.animationDelay = -(Date.now() % 2000) + "ms";
      btn.append(el("b", "", t.title));
      if(t.when || t.res){
        const line = el("small");
        line.append(el("em", "", t.when));
        if(t.res) line.append(el("i", "res " + t.res, t.res));
        btn.append(line);
      }
      btn.append(el("span", "", t.sub));
      btn.title = t.title + ": " + t.sub + (t.when ? " | started " + t.when : "") + (t.res ? " | " + t.res : "");
      btn.onclick = () => { selected = t.key; board(); detail(); };
      tiles.append(btn);
    }
    r.append(label, tiles); b.append(r);
  }
  b.scrollTop = top;
  b.scrollLeft = (n > count && atEnd) ? b.scrollWidth : left;   // follow new tiles unless you scrolled back
  count = n;
}

function detail(){
  let found = null, who = "";
  for(const row of (state.rows || [])) for(const t of row.tiles) if(t.key === selected){ found = t; who = row.id; }
  const now = JSON.stringify([who, found && [found.title, found.detail, found.image]]);
  if(now === shown) return;                       // unchanged: do not reload the picture every second
  shown = now;
  const d = $("detail"); d.replaceChildren();
  if(!found) return;
  d.append(el("h3", "", who + ": " + found.title), el("div", "", found.sub));
  for(const [k, v] of Object.entries(found.detail)){
    d.append(el("div", "muted", k), el("pre", "", typeof v === "string" ? v : JSON.stringify(v, null, 1)));
  }
  if(found.image){ const img = el("img"); img.src = "/img?p=" + encodeURIComponent(found.image); d.append(img); }
}

const COLORS = ["#257de0", "#f47230", "#c3c2b7"];
const PANELS = [
  {key: "cpu", title: "CPU", values: s => s.cpu, max: r => r.cores, unit: r => "of " + r.cores + " cores"},
  {key: "gpu", title: "GPU memory", values: s => s.gpu, max: r => r.gpu_total_gb,
   unit: r => "of " + r.gpu_total_gb + " GB"},
  {key: "busy", title: "GPU busy (whole card)", values: s => s.busy === null ? null : [s.busy], max: r => 100,
   unit: r => "%", line: true},
  {key: "watts", title: "GPU power (whole card)", values: s => s.watts == null ? null : [s.watts],
   max: r => Math.max(...r.history.map(s => s.watts || 0)) || 1,
   unit: r => "W", line: true}
];
const hover = {};                                    // panel key -> samples back from now, under the mouse

function panels(){
  for(const p of PANELS){
    const box = el("div", "panel"), svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 300 70"); svg.setAttribute("preserveAspectRatio", "none");
    svg.onmousemove = e => { const b = svg.getBoundingClientRect(), size = (state.resources || {}).size || 300;
      hover[p.key] = Math.round((1 - (e.clientX - b.left) / b.width) * (size - 1)); resources(); };
    svg.onmouseleave = () => { delete hover[p.key]; resources(); };
    p.svg = svg; p.text = el("div", "muted");
    box.append(el("b", "", p.title), svg, p.text);
    $("panels").append(box);
  }
}

function resources(){
  const r = state && state.resources;
  if(!r) return;
  const n = r.history.length;
  const x = i => (300 - (n - 1 - i) * 300 / (r.size - 1)).toFixed(1);       // newest at the right edge
  for(const p of PANELS){
    const max = p.max(r), data = r.history.map(p.values);
    const y = v => (70 - 68 * Math.min(v, max) / max).toFixed(1);
    let shapes = "";
    if(n && max && data[n - 1]){
      if(p.line){
        const points = data.map((v, i) => v ? x(i) + "," + y(v[0]) : "").join(" ");
        shapes = '<polyline fill="none" stroke="#2c2c2a" stroke-width="2" vector-effect="non-scaling-stroke" '
               + 'points="' + points + '"/>';
      } else {
        let low = data.map(() => 0);
        for(let k = 0; k < 3; k++){                  // stacked, the campaign at the bottom
          const high = data.map((v, i) => low[i] + (v ? v[k] : 0));
          const top = high.map((v, i) => x(i) + "," + y(v));
          const bottom = low.map((v, i) => x(i) + "," + y(v)).reverse();
          shapes += '<polygon fill="' + COLORS[k] + '" points="' + top.concat(bottom).join(" ") + '"/>';
          low = high;
        }
      }
    }
    const back = hover[p.key], i = back === undefined ? n - 1 : n - 1 - back;
    if(back !== undefined){
      const at = (300 - back * 300 / (r.size - 1)).toFixed(1);
      shapes += '<line x1="' + at + '" x2="' + at + '" y1="0" y2="70" stroke="#2c2c2a" '
              + 'vector-effect="non-scaling-stroke"/>';
    }
    p.svg.innerHTML = shapes;
    const v = data[i];
    let text = "no reading";
    if(v && p.line) text = v[0].toFixed(0) + " " + p.unit(r);
    else if(v) text = "campaign " + v[0].toFixed(1) + ", model " + v[1].toFixed(1) + ", other " + v[2].toFixed(1)
                      + " " + p.unit(r);
    p.text.textContent = (back === undefined ? "now: " : back + " s ago: ") + text;
  }
  let line = r.error ? "Monitor error: " + r.error : "";
  if(!r.error && r.ram_total_gb !== undefined){
    line = (r.running ? "Campaign processes: " + r.campaign_ram_gb + " GB RAM"
                      : "No campaign process on show is running")
         + " | local model " + r.model_ram_gb + " GB RAM | machine " + r.ram_used_gb + " of " + r.ram_total_gb
         + " GB RAM";
  }
  const b = state.booked;
  if(b) line += " | booked by finished steps: " + (b.cpu_core_s / 3600).toFixed(3) + " CPU core-hours, "
              + (b.gpu_s / 3600).toFixed(3) + " GPU hours";
  $("resline").textContent = line;
}

const imgUrl = path => "/img?p=" + encodeURIComponent(path);
function zoom(src){ const z = $("zoom"); z.firstElementChild.src = src; z.style.display = "block"; }
$("zoom").onclick = () => { $("zoom").style.display = "none"; };

const cards = new Map();                        // picture key -> its elements, kept so images are not reloaded
function gallery(){
  const strip = $("strip"), list = state.pictures || [];
  const atEnd = strip.scrollWidth - strip.clientWidth - strip.scrollLeft < 20;
  const keep = new Set(list.map(p => p.key));
  for(const [key, c] of cards) if(!keep.has(key)){ c.box.remove(); cards.delete(key); }
  $("picsec").style.display = list.length || state.final ? "" : "none";
  $("pictitle").textContent = !state.final ? "Pictures from this run (scroll sideways, click to enlarge)"
    : list.length ? "Final results: designs that meet every limit, best first (click to enlarge)"
    : "No design met every limit";
  const switched = strip.classList.contains("done") !== !!state.final;
  strip.classList.toggle("done", !!state.final);
  let added = false;
  list.forEach((p, i) => {
    let c = cards.get(p.key);
    if(!c){
      c = {box: el("figure"), img: el("img"), note: el("div", "muted"), cap: el("figcaption")};
      c.img.onclick = () => zoom(c.img.src);
      c.box.append(c.cap, c.img, c.note);
      cards.set(p.key, c); added = true;
    }
    c.box.className = "shot " + p.color;
    c.cap.textContent = p.title + " | " + p.sub;
    if(p.image && c.img.getAttribute("src") !== imgUrl(p.image)) c.img.setAttribute("src", imgUrl(p.image));
    c.img.style.display = p.image ? "" : "none";
    c.note.textContent = p.image ? "" : p.note || "";
    if(strip.children[i] !== c.box) strip.insertBefore(c.box, strip.children[i] || null);
  });
  if(state.final){ if(switched) strip.scrollLeft = 0; }         // the results start at the best design
  else if(added && atEnd) strip.scrollLeft = strip.scrollWidth; // follow new pictures unless you scrolled back
}
$("strip").onwheel = e => {                                     // the mouse wheel scrolls the strip sideways
  const s = $("strip");
  if(s.scrollWidth > s.clientWidth && Math.abs(e.deltaY) > Math.abs(e.deltaX)){
    s.scrollLeft += e.deltaY; e.preventDefault();
  }
};

async function tick(){
  try{
    const next = await (await fetch("/state", {cache: "no-store"})).json();
    if(state && state.run !== next.run){ selected = null; count = 0; }
    state = next;
    header(); budget(); resources(); board(); gallery(); detail();
    $("log").textContent = (state.log || []).join("\\n");
  }catch(e){
    $("head").textContent = "Lost contact with live_view.py (" + e + ")";
  }
  setTimeout(tick, 1000);
}
panels();
tick();
</script></body></html>
"""


# ---------------- the server ----------------
def make_handler(fixed, base, monitor=None, painter=None, spending=None):
    usage = UsageTail()                        # what each run has used, from the ledger, read incrementally

    def current():
        return fixed or newest_run(base)

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, kind, body):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                return self.send(200, "text/html; charset=utf-8", PAGE.encode())
            run_dir = current()
            if url.path == "/state":
                try:
                    state = build_state(run_dir, painter, usage, spending) if run_dir else {
                        "run": None, "message": f"Waiting for a run under {base}/ ...", "rows": [], "log": []}
                    if monitor:
                        state["resources"] = monitor.snapshot()
                except Exception as e:          # a half-written file: say so and try again next second
                    return self.send(500, "text/plain", repr(e).encode())
                return self.send(200, "application/json", json.dumps(state, default=str).encode())
            if url.path == "/img" and run_dir:
                root = run_dir.resolve()
                path = (root / parse_qs(url.query).get("p", [""])[0]).resolve()
                if path.suffix == ".png" and path.is_relative_to(root) and path.is_file():
                    return self.send(200, "image/png", path.read_bytes())
            return self.send(404, "text/plain", b"not found")

        def log_message(self, *args):           # no request log: the page asks every second
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Live view of a campaign in the browser.")
    ap.add_argument("run_folder", nargs="?", help="one run folder (default: follow the newest run)")
    ap.add_argument("--base", default="runs", help="where to look for the newest run")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 shows it to other machines on your network")
    ap.add_argument("--spending", help='limits for a finished run that saved none (a running one is read from '
                                       'its command line): "default" or JSON, for example \'{"usd": 0.05}\'')
    a = ap.parse_args()
    spending = None
    if a.spending == "default":
        from budget import DEFAULT_LIMITS
        spending = dict(DEFAULT_LIMITS)
    elif a.spending:
        try:
            spending = json.loads(a.spending)
        except ValueError as e:
            ap.error(f"--spending is not JSON: {e}")
        if not isinstance(spending, dict):
            ap.error("--spending must be a JSON object, for example '{\"usd\": 0.05}'")
    fixed = pathlib.Path(a.run_folder) if a.run_folder else None
    if fixed and not fixed.is_dir():
        ap.error(f"no such folder: {fixed}")
    monitor = Monitor(lambda: fixed or newest_run(a.base))
    server = ThreadingHTTPServer((a.host, a.port), make_handler(fixed, a.base, monitor, Painter(), spending))
    print(f"live view on http://localhost:{a.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
