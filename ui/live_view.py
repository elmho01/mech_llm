"""Live view of a campaign in the browser, and a second way to run one next to the terminal: start a campaign,
answer its questions, send it messages, stop it, and watch it: one row per design, one tile per step, new tiles
added on the right.

    python -m ui.live_view                       follow the newest run under runs/ (start it before or during a run)
    python -m ui.live_view RUN_FOLDER            show one run (the folder given to run_campaign as workdir)
    python -m ui.live_view --port 8800           default port 8765

Then open http://localhost:8765. Click a tile for its error, reason, settings or picture.

It reads what the campaign already writes (events.txt, decisions.jsonl, <design>/job.json,
<design>/stages/NN_*.json, <design>/result.json and each solve's folder). The only things it writes are what you
type, into the run's inbox.jsonl, and a new run's folder when you launch one (live_control.py). Start it with the
python the campaign uses, from the repository folder, with ANTHROPIC_API_KEY set if the cloud model is needed.
Launching and sending work only on the default --host (this machine); on another address the page is read-only.
Standard library only, except for the result pictures.

Under the board, a scrolling strip shows each face selection and each simulation as it arrives. When the run is
over, the strip holds only the final simulation of each design that meets every limit, best first (scoring.py's
ranking). The simulation pictures are drawn here, at low priority, by harnesses/result_harness.py (numpy and matplotlib, so start this with the
python the campaign uses) and saved as result.png in the solve's folder.

The box at the top is the campaign: its status, the budget used against the session's limits, the form to start one, its console (the ledger tables printed to the
terminal are left out), the question it is waiting on and what you send it. The ledger is in <run folder>/ledger.csv.

Colours: teal worked or meets every limit, amber near miss, red failed or far off, blue running now,
purple a controller decision, gray waiting, cancelled or discarded.
Badge: what the step ran on: GPU (local model, or the linear solve; its meshing and assembly are on the CPU),
CPU (a solve on the CPU, or a coded rule) or cloud (the cloud model).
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

from ui.live_control import Control, round_of, session_of
from ui.run_flowchart import NEAR, _design_dirs, _json, _limits, _outcome, _short_error, _stage_records
from core.runner import run_harness
from core.scoring import Design, Objective, default_limits, score_designs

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
OVER = re.compile(r"^AuCaM: (?:campaign|round) over \(([^;)]*).*?(?:cloud \$([\d.]+))?\)?$")
SOLVING = re.compile(r"^AuCaM: (\S+) simulation solving on the (GPU|CPU)")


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
                                 "cpu": False}
            s["started"][(did, stage, int(q.group(3) or 1))] = at
        elif q := SOLVING.match(line):
            if q.group(1) in s["running"]:
                s["running"][q.group(1)]["cpu"] = q.group(2) == "CPU"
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
        elif line.startswith(("Campaign ends", "Round ends")):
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
    if rec.get("stage") == "solve":                  # every solve is on the CPU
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
            why_not = "over the mass limit" if st.get("status") == "over_mass" else "failed at the CAD gate"
            detail = dict(common, status=st.get("status"),
                          **{"carried on to setup": "yes" if kept == f"rebuild{k}" else None})
            tiles.append(tile(f"{did}/{name}/rebuild{k}", "teal" if ok else "red", f"Redesign {k}",
                              "rebuilt" if ok else why_not, detail, at=at,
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
    elif stage == "solve" and (rec.get("mesh") or {}).get("n_nodes"):
        title += f" ({rec['mesh']['n_nodes']:,} nodes)"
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
            res = "cloud" if title.startswith("LLM:") else "CPU" if title.startswith(("Rules:", "Code:")) else ""
            out.setdefault(did, []).append(tile(f"{did}/d{n}", colour, title, sub, detail, at=at, res=res))

    for n, row in enumerate(rows):
        did, act, at = row.get("design_id"), row.get("action") or {}, row.get("ts") or 0.0
        decider = str(row.get("decider") or "")
        if decider in ("crash", "AuCaM"):
            title, sub = (("Crashed", "workflow error") if decider == "crash" else
                          ("Cancelled", "by AuCaM"))
            add(did, n, at, title, sub, {"error": act.get("why")}, "red")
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
            if (decider == "llm" and row.get("after") and act.get("kind") == "stop"
                    and not any(a.get("action") == "stop" for a in row.get("applied") or [])):
                # the model was asked, but its reply had nothing for this design: code ended it
                add(did, f"{n}.end", at, "Code: stop", act.get("why") or "", {"why": act.get("why")})
            elif not row.get("applied") and row.get("after"):
                title = "LLM unavailable" if decider.startswith("fallback") else "LLM: no action"
                add(did, n, at, title, act.get("why") or "", {"why": act.get("why"), "error": row.get("error")})
        elif act.get("kind") in ("rerun", "stop"):
            who = "Rules" if decider == "rules" else "Code"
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
        level = (rec.get("inputs") or {}).get("fidelity") or ""
        nodes = (rec.get("mesh") or {}).get("n_nodes")
        if not level and nodes:             # no fidelity levels (setup_prepares): the mesh is named by its size
            level = f"{nodes:,} nodes"
        out.append({"folder": path.parent, "at": at, "metrics": metrics, "fidelity": level})
    return sorted(out, key=lambda s: s["at"])


def mesh_name(level):
    """"coarse mesh", or "212,000 nodes" for a mesh that is named by its size."""
    return level if level.endswith("nodes") else f"{level} mesh"


def numbers(m):
    return f"{m['max_disp_mm']:.3g} mm, {m['mass_g']:.0f} g, SF {m['safety_factor']:.2f}"


def drawn(run_dir, painter, did, solve, first=False):
    """(relative path of the simulation's picture or None, why not)."""
    note = painter.want(solve["folder"], f"{did}, {mesh_name(solve['fidelity'])}: {numbers(solve['metrics'])}",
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
                    "title": f"#{rank} {did} ({mesh_name(s['fidelity'])})", "sub": numbers(s["metrics"])})
    return out


# ---------------- the whole picture ----------------
def build_state(run_dir, painter=None):
    """Everything the page shows of one round's folder (live_control.Control.state adds the rest)."""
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
    shots, found = [], {}
    done = ev["status"] in ("ending", "over")
    for did in ids:
        d = dirs.get(did, run_dir / did)
        stages = _stage_records(d)
        job = _json(d / "job.json") or {}
        tokens = 0
        for r in stages:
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
        if any(t["title"] in ("Crashed", "Cancelled") for t in tiles):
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
            ended = _json(d / "ended.json") or {}            # not in runs made before it was written
            if ended.get("by"):
                head += f" ({ended['by']})"
            tiles.append(tile(f"{did}/end", colour, head, text,
                              {"ended by": ended.get("by"), "why it ended": ended.get("why"),
                               "reason": res.get("reason"), "error": res.get("error")}))
            tiles[-1]["final"] = True
        if run:
            tiles[-1]["pulse"] = True
        rows.append({"id": did, "origin": ev["origin"].get(did, ""), "intent": job.get("intent", ""), "tiles": tiles,
                     "tokens": tokens})
    pictures = (final_pictures(run_dir, painter, found, limits, discarded) if done
                else sorted(shots, key=lambda s: s["at"]))
    return {"final": done, "pictures": pictures,
            "run": str(run_dir), "status": ev["status"], "end": ev["end"], "clock": round(clock),
            "quiet": round(quiet_s), "limits": limits, "usd": round(ev["usd"], 4), "meets": meets,
            "busy": list(ev["busy"].values()), "rows": rows, "log": ev["log"][-12:]}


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
 #budget{margin:6px 0}
 #budget .meters{display:flex;flex-wrap:wrap;gap:6px 24px;margin-top:4px}
 .meter{width:250px} .meter .top{display:flex;justify-content:space-between;font-size:12px}
 .meter .bar{position:relative;height:10px;background:#F1EFE8;border-radius:5px;margin:3px 0;overflow:hidden}
 .meter .fill{height:100%;border-radius:5px 0 0 5px;transition:width .5s}
 .meter .fill.teal{background:#0F6E56} .meter .fill.amber{background:#854F0B} .meter .fill.red{background:#A32D2D}
 .meter .held{position:absolute;top:0;bottom:0;background:#c3c2b7}
 .box{border:1px solid #e3e1d8;border-radius:8px;padding:8px 10px;margin-top:10px;max-width:1290px}
 .box summary{cursor:pointer;font-weight:bold}
 #head{margin:4px 0} #launch{margin:6px 0 10px}
 input,select,textarea,.btn{font:inherit;padding:4px 8px;border:1px solid #c3c2b7;border-radius:5px;background:#fff}
 textarea{box-sizing:border-box;width:100%;margin-top:6px} input.short{width:5em} input.wide{width:26em;max-width:100%}
 .btn{cursor:pointer} .btn.main{background:#185FA5;border-color:#185FA5;color:#fff}
 .btn.stop{border-color:#A32D2D;color:#A32D2D} .btn:disabled{opacity:.45;cursor:default}
 .form{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin-top:6px}
 #console{max-height:320px;overflow:auto;background:#F7F6F1;border-radius:6px;padding:8px}
 #question{display:none;background:#FAEEDA;border:1px solid #854F0B;color:#633806;border-radius:6px;padding:6px 10px;
           margin:6px 0;font-weight:bold}
 #say{flex:1;min-width:240px}
</style></head><body>
<h1>Campaign live view</h1>
<div class="box">
 <b>Campaign</b> <span class="muted" id="alive"></span>
 <div id="head"></div>
<div id="budget" style="display:none"></div>
<details id="launch">
 <summary>New campaign</summary>
 <textarea id="request" rows="3" placeholder="The design request, e.g. A 6061 aluminum bracket that bolts to a wall and carries 20 kg ..."></textarea>
 <div class="form">
  <label>Mode <select id="mode"></select></label>
  <label>Designs <input class="short" id="n" inputmode="numeric" placeholder="default"></label>
  <label>Rounds <input class="short" id="rounds" inputmode="numeric" placeholder="default"></label>
  <label>Goal <input class="short" id="goal" inputmode="numeric" placeholder="default"></label>
  <label>Profile <select id="profile"></select></label>
  <label>Spending <input class="wide" id="spending"></label>
  <label><input type="checkbox" id="yes"> launch without asking</label>
  <label><input type="checkbox" id="active"> ask about assumed values</label>
  <button class="btn main" id="go">Launch</button>
 </div>
 <div class="muted" id="launchnote" style="margin-top:4px"></div>
</details>
 <pre id="console"></pre>
 <div id="question"></div>
 <div class="form">
  <input id="say" placeholder="Answer the question, or send the campaign a message">
  <button class="btn main" id="send">Send</button>
  <button class="btn" id="enter">Accept (Enter)</button>
  <button class="btn" id="yesbtn">y</button>
  <button class="btn" id="nobtn">n</button>
  <button class="btn" id="pause">Pause</button>
  <button class="btn stop" id="stop">Stop campaign</button>
 </div>
 <div class="muted" id="sendnote" style="margin-top:4px"></div>
</div>
<div style="margin-top:8px">
 <span class="key teal">worked / meets limits</span><span class="key amber">near miss</span>
 <span class="key red">failed / far off</span><span class="key blue">running</span>
 <span class="key purple">controller</span><span class="key gray">waiting / discarded</span>
</div>
<div class="muted" style="margin-top:6px">Runs on: <i class="res GPU">GPU</i> <i class="res CPU">CPU</i>
 <i class="res cloud">cloud</i></div>
<div id="board"></div>
<div id="picsec" style="display:none">
 <h3 id="pictitle" style="font-size:14px;margin:8px 0"></h3>
 <div id="strip"></div>
</div>
<div id="detail"></div>
<div id="zoom"><img alt=""></div>
<script>
let state = null, selected = null, shown = "", count = 0;
const $ = id => document.getElementById(id);
function el(tag, cls, text){ const e = document.createElement(tag); if(cls) e.className = cls;
  if(text !== undefined) e.textContent = text; return e; }

function header(){
  const h = $("head"); h.replaceChildren();
  if(!state.run){ h.append(el("div", "muted", state.message)); return; }
  const L = state.limits;
  const held = state.ui && state.ui.paused;      // no new stage starts until resume
  let line = state.status.toUpperCase() + (held ? " (PAUSED)" : "") + " | " + state.clock + " s | "
           + state.rows.length + " designs | " + state.meets + " meeting every limit";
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
let budgetOf = null;
function budget(){
  const box = $("budget"), U = state.ui, items = (U && U.budget) || [];
  box.style.display = items.length ? "" : "none";
  if(!items.length) return;
  if(budgetOf !== U.session){ box.replaceChildren(); meters.clear(); budgetOf = U.session; }
  if(!box.querySelector(".meters")){
    box.replaceChildren(el("b", "", "Budget used"), el("div", "meters"), el("div", "muted"));
    meters.clear();
  }
  const row = box.querySelector(".meters");
  for(const it of items){
    let m = meters.get(it.key);
    if(!m){
      m = {box: el("div", "meter"), name: el("span"), nums: el("span"), bar: el("div", "bar"), fill: el("div", "fill"),
           held: el("div", "held")};
      const top = el("div", "top"); top.append(m.name, m.nums);
      m.bar.append(m.held, m.fill); m.box.append(top, m.bar);
      meters.set(it.key, m); row.append(m.box);
    }
    const [name, fmt] = BUDGET[it.key] || [it.key, v => String(v)];
    const share = it.limit ? it.spent / it.limit : null;
    m.name.textContent = name;
    m.nums.textContent = fmt(it.spent) + (it.limit ? " of " + fmt(it.limit) + " (" + (share * 100).toFixed(0) + "%)"
                                                   : " (no limit)");
    m.fill.style.cssText = "position:relative;width:" + (share === null ? 0 : Math.min(100, share * 100)) + "%";
    m.fill.className = "fill " + (share >= 0.9 ? "red" : share >= 0.7 ? "amber" : "teal");
    m.held.style.left = "0";
    m.held.style.width = (it.limit ? Math.min(100, (it.spent + it.in_flight) / it.limit * 100) : 0) + "%";
    m.box.title = it.in_flight ? fmt(it.in_flight) + " more is held for what is running (grey)" : "";
  }
  box.lastChild.textContent = "AuCaM's totals for the whole session, planning included. Grey: held for what is "
                            + "running now.";
}

// ---- the campaign: launch, answer, send, stop ----
let optionsDone = false, askedAt = null;
function options(){
  const o = state.options;
  if(optionsDone || !o) return;
  optionsDone = true;
  for(const m of o.modes){ const x = el("option", "", m); x.value = m; $("mode").append(x); }
  $("mode").value = o.modes.includes("llm") ? "llm" : o.modes[0];
  const d = el("option", "", "default"); d.value = ""; $("profile").append(d);
  for(const p of o.profiles){ const x = el("option", "", p); x.value = p; $("profile").append(x); }
  $("spending").placeholder = "default " + JSON.stringify(o.spending);
  if(!state.ui || !state.ui.session) $("launch").open = true;
}

function talk(){
  const U = state.ui || {}, con = $("console");
  const atEnd = con.scrollHeight - con.clientHeight - con.scrollTop < 30;
  const text = U.console || (state.log || []).join("\\n") || "Nothing has run yet.";   // old runs: events
  if(con.textContent !== text){ con.textContent = text; if(atEnd) con.scrollTop = con.scrollHeight; }
  const q = $("question");
  q.style.display = U.prompt ? "block" : "none";
  q.textContent = U.prompt ? "Waiting for your answer: " + U.prompt : "";
  if(U.asked !== askedAt){ askedAt = U.asked; $("sendnote").textContent = ""; }
  $("alive").textContent = U.running ? "running" : U.session_end ? "over (" + U.session_end + ")" : "not running";
  const canDo = U.running && !state.readonly;
  for(const id of ["say", "send", "pause", "stop"]) $(id).disabled = !canDo;
  $("pause").textContent = U.paused ? "Resume" : "Pause";
  for(const id of ["enter", "yesbtn", "nobtn"]) $(id).disabled = !canDo || !U.prompt;
  $("go").disabled = !!U.running || !!state.readonly;
  if(state.readonly) $("launchnote").textContent = "Read-only: the live view is not on this machine's own address.";
}

async function post(path, body){
  const r = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json", "X-Live-View": "1"},
                              body: JSON.stringify(body)});
  return r.json();
}
async function send(text){
  const out = await post("/send", {text});
  $("sendnote").textContent = out.ok ? "sent" + (text ? ": " + text : " (Enter)") : out.message;
  if(out.ok) $("say").value = "";
}
$("send").onclick = () => { if($("say").value.trim()) send($("say").value.trim()); };
$("say").onkeydown = e => { if(e.key === "Enter" && ($("say").value.trim() || (state.ui || {}).prompt))
                              send($("say").value.trim()); };
$("enter").onclick = () => send("");
$("yesbtn").onclick = () => send("y");
$("nobtn").onclick = () => send("n");
$("pause").onclick = () => send((state.ui || {}).paused ? "resume" : "pause");
$("stop").onclick = () => { if(confirm("Stop the campaign? Running stages get a moment to finish.")) send("stop"); };
$("go").onclick = async () => {
  const body = {};
  for(const id of ["request", "mode", "n", "rounds", "goal", "profile", "spending"]) body[id] = $(id).value;
  body.yes = $("yes").checked; body.active = $("active").checked;
  $("go").disabled = true;
  const out = await post("/launch", body);
  $("launchnote").textContent = out.ok ? "Started in " + out.message : out.message;
  if(out.ok) $("launch").open = false;
};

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
    options(); header(); talk(); budget(); board(); gallery(); detail();
  }catch(e){
    $("head").textContent = "Lost contact with live_view.py (" + e + ")";
  }
  setTimeout(tick, 1000);
}
tick();
</script></body></html>
"""


# ---------------- the server ----------------
LOOPBACK = ("127.0.0.1", "localhost", "::1")
MAX_POST = 20_000


def make_handler(fixed, control, painter=None, host="127.0.0.1", port=8765):
    """fixed: the run folder named on the command line, or None to follow the newest. control: live_control.Control.
    Starting a campaign runs programs and spends money, so it is offered only on this machine's own address, and
    only to the page itself: the Host header must name it, and a POST needs a header another site cannot add."""
    local = host in LOOPBACK
    hosts = {f"{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")}

    def current():
        """(session folder, the folder of its newest round)."""
        if fixed:
            session = session_of(fixed)
            return session, round_of(session) if session == fixed else fixed
        session = control.session(newest_run(control.base))
        return session, round_of(session) if session else None

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, kind, body):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def answer(self, code, ok, message):
            self.send(code, "application/json", json.dumps({"ok": ok, "message": message}).encode())

        def named_right(self):
            return not local or self.headers.get("Host") in hosts

        def do_GET(self):
            if not self.named_right():
                return self.send(403, "text/plain", b"forbidden")
            url = urlparse(self.path)
            if url.path == "/":
                return self.send(200, "text/html; charset=utf-8", PAGE.encode())
            session, run_dir = current()
            if url.path == "/state":
                try:
                    if run_dir and (run_dir / "events.txt").is_file():
                        state = build_state(run_dir, painter)
                    else:
                        state = {"run": None, "rows": [], "log": [], "message":
                                 "No round yet (planning, or it did not start): see the console below." if session else
                                 f"No run under {control.base}/ yet: start one above or in a terminal."}
                    state.update(ui=control.state(session), options=control.options(), readonly=not local)
                except Exception as e:          # a half-written file: say so and try again next second
                    return self.send(500, "text/plain", repr(e).encode())
                return self.send(200, "application/json", json.dumps(state, default=str).encode())
            if url.path == "/img" and run_dir:
                root = run_dir.resolve()
                path = (root / parse_qs(url.query).get("p", [""])[0]).resolve()
                if path.suffix == ".png" and path.is_relative_to(root) and path.is_file():
                    return self.send(200, "image/png", path.read_bytes())
            return self.send(404, "text/plain", b"not found")

        def do_POST(self):
            origin = self.headers.get("Origin")
            if (not local or not self.named_right() or self.headers.get("X-Live-View") != "1"
                    or not (self.headers.get("Content-Type") or "").startswith("application/json")
                    or (origin and urlparse(origin).netloc not in hosts)):
                return self.answer(403, False, "not allowed from here")
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_POST:
                    return self.answer(413, False, "too long")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError
            except ValueError:
                return self.answer(400, False, "not a JSON object")
            path = urlparse(self.path).path
            try:
                if path == "/launch":
                    ok, message = control.launch(data)
                elif path == "/send":
                    ok, message = control.send(current()[0], data.get("text", ""))
                else:
                    return self.answer(404, False, "not found")
            except OSError as e:
                ok, message = False, str(e)
            return self.answer(200, ok, message)

        def log_message(self, *args):           # no request log: the page asks every second
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Live view of a campaign in the browser, and a way to run one.")
    ap.add_argument("run_folder", nargs="?", help="one run folder (default: follow the newest run)")
    ap.add_argument("--base", default="runs", help="where runs are looked for and launched")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 shows it to other machines on your network, read-only")
    a = ap.parse_args()
    fixed = pathlib.Path(a.run_folder).resolve() if a.run_folder else None
    if fixed and not fixed.is_dir():
        ap.error(f"no such folder: {fixed}")
    control = Control(a.base)
    server = ThreadingHTTPServer((a.host, a.port),
                                 make_handler(fixed, control, Painter(), a.host, a.port))
    print(f"live view on http://localhost:{a.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
