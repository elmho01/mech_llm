"""What a run folder holds, as the page and the flowchart show it: one row per design, one tile per step.

    build_state(folder)      one round: rows of tiles, pictures, counts, the newest events
    session_state(folder)    the session around it: console output, budget, how it ended
    newest_run()             the folder that was written to last

It only reads what the campaign writes anyway (events.txt, decisions.jsonl, <design>/job.json, <design>/stages/NN_*.json,
<design>/result.json, console.txt, budget.json, session.json). The one thing it writes is the picture of a simulation,
result.png in the solve's folder (Painter).

Colours: teal worked or meets every limit, amber near miss (misses the limits by up to 30% in sum), red failed or far
off, blue running now, purple a controller decision, gray waiting, cancelled or discarded.
Badge: what the step ran on: GPU (the local model), CPU (a solve, or a coded rule) or cloud (the cloud model).
"""
import json
import pathlib
import re
import tempfile
import threading
import time

from campaign import books
from core import scoring
from core.processes import run_harness

NEAR = 0.30                       # a near miss: the summed miss, as a fraction of the limits
CONSOLE_BYTES = 40_000            # how much of the end of console.txt the page shows
BUDGET_KEYS = ("usd", "cpu_hours", "gpu_hours", "cloud_tokens", "local_tokens")

STAGE_OF = {"CAD": "design", "face selection": "setup", "simulation": "solve"}
NAMES = {"design": "Design attempt", "setup": "Face selection", "solve": "Simulation"}
NEXT = {"design": "setup", "setup": "solve"}
WORDS = "(CAD|face selection|simulation)"

# the lines of events.txt, written by campaign_log.py, base.py, llm_mode.py and aucam_run.py
LINE = re.compile(r"^\[\s*([\d.]+)s\] (.*)$")
QUEUED = re.compile(r"^(\S+)  queued(?: \(([^)]*)\))?")
STARTED = re.compile(rf"^(\S+)  {WORDS} started(?: \(try (\d+)\))?")
ENDED = re.compile(rf"^(\S+)  {WORDS} (done|failed)")
REDO = re.compile(rf"^(\S+)  redo {WORDS}")
AGAIN = re.compile(r"^(\S+)  (?:solving again|close to)")
CLOSED = re.compile(r"^(\S+)  (?:kept|stopped|discarded)")
ASKED = re.compile(r"^LLM: asked the cloud model \(call (\d+)\) about (.*)$")
ABOUT_DESIGN = re.compile(rf"^(\S+): {WORDS} ")
ANSWERED = re.compile(r"^LLM: (?:answered )?call (\d+) ")
COST = re.compile(r"^LLM: answered call .*\$([\d.]+)\)")
OVER = re.compile(r"^(?:AuCaM: )?(?:campaign|round) over \(([^;)]*)")


# ---------------- finding the run ----------------
def newest_run(base="runs"):
    """The folder under `base` that a campaign wrote to last, or None."""
    found = []
    for depth in range(5):
        for name in ("events.txt", "console.txt"):
            found += pathlib.Path(base).glob("*/" * depth + name)
    try:
        return max(found, key=lambda p: p.stat().st_mtime).parent if found else None
    except OSError:
        return None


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


# ---------------- reading the run folder ----------------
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
    if res.get("reason") == "unconfirmed":                # near a limit and the finer solve failed: it has numbers
        return "red", "Failed", "unconfirmed"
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


def _design_dirs(run_dir):
    return [p for p in run_dir.iterdir()
            if p.is_dir() and ((p / "job.json").exists() or (p / "result.json").exists() or (p / "stages").is_dir())]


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
            s["running"][did] = {"stage": stage, "launch_no": int(q.group(3) or 1), "at": at}
            s["started"][(did, stage, int(q.group(3) or 1))] = at
        elif q := ENDED.match(line):
            did, stage = q.group(1), STAGE_OF[q.group(2)]
            s["running"].pop(did, None)
            if q.group(3) == "done" and stage in NEXT and s["status"] == "running":
                s["waiting"][did] = NEXT[stage]
        elif q := REDO.match(line):
            s["waiting"][q.group(1)] = STAGE_OF[q.group(2)]
        elif q := AGAIN.match(line):                # the same faces are meshed again first
            s["waiting"][q.group(1)] = "setup"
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
            s["end"] = s["end"] or q.group(1).replace("_", " ")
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
    """(colour, word) of one solve against the limits, as _outcome() colours a final result."""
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
            if decider == "llm" and row.get("after") and act.get("kind") == "stop":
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
                    r = run_harness("result", [spec], 300)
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
        if not level and nodes:             # no fidelity levels (llm mode): the mesh is named by its size
            level = f"{nodes:,} nodes"
        out.append({"folder": path.parent, "at": at, "metrics": metrics, "fidelity": level})
    return sorted(out, key=lambda s: s["at"])


def mesh_name(level):
    """"medium mesh", or "212,000 nodes" for a mesh that is named by its size."""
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
    picks, priorities = {}, None
    for did, sims in found.items():
        res = _json(run_dir / did / "result.json") or {}
        if did in discarded or not sims or res.get("status") == "failed":
            continue
        final = res.get("metrics") or {}
        same = [s for s in sims if s["metrics"]["max_disp_mm"] == final.get("max_disp_mm")]
        picks[did] = (same or sims)[-1]
        priorities = priorities or ((_json(run_dir / did / "job.json") or {}).get("requirements") or {}).get("priorities")
    rows = [{"design_id": did, "status": "success", "metrics": s["metrics"]} for did, s in picks.items()]
    out = []
    for d in scoring.rank(rows, limits, priorities or {}):
        if not d["feasible"]:
            continue
        did, s = d["design_id"], picks[d["design_id"]]
        image, note = drawn(run_dir, painter, did, s, first=True)
        out.append({"key": f"{did}/final", "image": image, "note": note, "color": "teal",
                    "title": f"#{d['rank']} {did} ({mesh_name(s['fidelity'])})", "sub": numbers(s["metrics"])})
    return out


# ---------------- the whole picture ----------------
def build_state(run_dir, painter=None):
    """Everything the page shows of one round's folder."""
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
        if good and did not in discarded and (_json(d / "result.json") or {}).get("status") != "failed":
            meets += grade((good[-1].get("result") or {}).get("metrics") or {}, limits)[0] == "teal"
        run = ev["running"].get(did)
        if run and any(r.get("stage") == run["stage"] and r.get("launch_no") == run["launch_no"] for r in stages):
            run = None                           # its record is written: finished
        if any(t["title"] in ("Crashed", "Cancelled") for t in tiles):
            run = None
        if run:
            title = f"{NAMES[run['stage']]} {run['launch_no']}"
            epoch = ev["mtime"] - ev["last"] + run["at"] if ev["mtime"] else None
            sub, res = f"running, {max(0.0, clock - run['at']):.0f} s", "CPU" if run["stage"] == "solve" else "GPU"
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


# ---------------- the session ----------------
def session_state(session):
    """What the page shows about the session as a whole."""
    if session is None:
        return {"session": None}
    try:
        console = (session / "console.txt").read_bytes()[-CONSOLE_BYTES:].decode("utf-8", "replace")
    except OSError:
        console = ""
    return {"session": str(session), "console": console, "budget": budget_bars(session),
            "session_end": (_json(session / "session.json") or {}).get("end_reason") or None}


def budget_bars(session):
    """One bar per dimension, from AuCaM's totals (budget.json)."""
    view = _json(session / "budget.json")
    if not isinstance(view, dict):
        return []
    limits, spent, held = (view.get(k) or {} for k in ("limits", "spent", "in_flight"))
    booked = books.spending(books.read(session))
    shown = [k for k in BUDGET_KEYS if limits.get(k)] or ["usd", "cpu_hours", "gpu_hours"]
    return [{"key": k, "limit": limits.get(k), "spent": spent.get(k, booked[k]) or 0, "in_flight": held.get(k) or 0}
            for k in shown]
