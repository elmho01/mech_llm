"""Live view of a campaign in the browser: one row per design, one tile per step, new tiles added on the right.

    python live_view.py                       follow the newest run under runs/ (start it before or during a run)
    python live_view.py RUN_FOLDER            show one run (the folder given to run_campaign as workdir)
    python live_view.py --port 8800           default port 8765

Then open http://localhost:8765. Click a tile for its error, reason, settings or picture.

Read only: it reads what the campaign already writes (events.txt, decisions.jsonl, <design>/job.json,
<design>/stages/NN_*.json, <design>/result.json) and never touches the run. Standard library only.

Colours: teal worked or meets every limit, amber near miss, red failed or far off, blue running now,
purple a controller decision, gray waiting, cancelled or discarded.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from run_flowchart import NEAR, _design_dirs, _json, _limits, _outcome, _short_error, _stage_records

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
            s["running"][did] = {"stage": stage, "launch_no": int(q.group(3) or 1), "at": at, "fidelity": q.group(4)}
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
def tile(key, colour, title, sub="", detail=None, image=None, at=0.0, when=""):
    detail = {k: v for k, v in (detail or {}).items() if v not in (None, "", [], {})}
    return {"key": key, "color": colour, "title": title, "sub": sub, "detail": detail, "image": image, "at": at,
            "when": when}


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


def stage_tile(run_dir, did, index, rec, limits, started):
    stage, status = rec.get("stage"), rec.get("status")
    when = stamp(rec.get("started_at"), started.get((did, stage, rec.get("launch_no", 1))))
    secs = sum((rec.get("seconds") or {}).values())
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
    detail = {"started": when, "time": f"{secs:.1f} s", "error": rec.get("error"),
              "given a hint": rec.get("hint_given") or None,
              "metrics": {k: v for k, v in metrics.items() if v is not None},
              "faces": rec.get("choice"), "mesh": rec.get("mesh"), "warnings": rec.get("warnings"),
              "settings": rec.get("settings")}
    return tile(f"{did}/{index}", colour, title, sub, detail, picture(run_dir, rec.get("view_path")),
                rec.get("started_at") or 0.0, when)


def decision_tiles(rows):
    """(design_id -> tiles, discarded ids). Routine moves to the next stage get no tile."""
    out, discarded = {}, set()

    def add(did, n, at, title, sub, detail, colour="purple"):
        if did:
            out.setdefault(did, []).append(tile(f"{did}/d{n}", colour, title, sub, detail, at=at))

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


# ---------------- the whole picture ----------------
def build_state(run_dir):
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
    for did in ids:
        d = dirs.get(did, run_dir / did)
        stages = _stage_records(d)
        job = _json(d / "job.json") or {}
        tiles = [stage_tile(run_dir, did, i, r, limits, ev["started"]) for i, r in enumerate(stages)]
        tiles += decisions.get(did, [])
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
            tiles.append(tile(f"{did}/run", "blue", title, f"running, {max(0.0, clock - run['at']):.0f} s",
                              when=stamp(epoch, run["at"])))
        elif did in ev["deciding"].values():
            tiles.append(tile(f"{did}/ask", "purple", "LLM deciding", "waiting for the cloud model"))
            tiles[-1]["pulse"] = True
        elif did in ev["waiting"]:
            tiles.append(tile(f"{did}/wait", "gray", NAMES[ev["waiting"][did]], "waiting for a slot"))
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
        rows.append({"id": did, "origin": ev["origin"].get(did, ""), "intent": job.get("intent", ""), "tiles": tiles})
    return {"run": str(run_dir), "status": ev["status"], "end": ev["end"], "clock": round(clock),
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
 .tile small{display:block;font-size:11px;opacity:.75;white-space:nowrap}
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
</style></head><body>
<h1>Campaign live view</h1>
<div id="head"></div>
<div style="margin-top:8px">
 <span class="key teal">worked / meets limits</span><span class="key amber">near miss</span>
 <span class="key red">failed / far off</span><span class="key blue">running</span>
 <span class="key purple">controller</span><span class="key gray">waiting / discarded</span>
</div>
<div id="board"></div>
<div id="detail"></div>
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
    for(const t of row.tiles){
      n++;
      const btn = el("button", "tile " + t.color + (t.final ? " final" : "") + (t.pulse ? " pulse" : "")
                               + (t.key === selected ? " selected" : ""));
      if(t.pulse) btn.style.animationDelay = -(Date.now() % 2000) + "ms";
      btn.append(el("b", "", t.title));
      if(t.when) btn.append(el("small", "", t.when));
      btn.append(el("span", "", t.sub));
      btn.title = t.title + ": " + t.sub + (t.when ? " | started " + t.when : "");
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

async function tick(){
  try{
    const next = await (await fetch("/state", {cache: "no-store"})).json();
    if(state && state.run !== next.run){ selected = null; count = 0; }
    state = next;
    header(); board(); detail();
    $("log").textContent = (state.log || []).join("\\n");
  }catch(e){
    $("head").textContent = "Lost contact with live_view.py (" + e + ")";
  }
  setTimeout(tick, 1000);
}
tick();
</script></body></html>
"""


# ---------------- the server ----------------
def make_handler(fixed, base):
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
                    state = build_state(run_dir) if run_dir else {
                        "run": None, "message": f"Waiting for a run under {base}/ ...", "rows": [], "log": []}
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
    a = ap.parse_args()
    fixed = pathlib.Path(a.run_folder) if a.run_folder else None
    if fixed and not fixed.is_dir():
        ap.error(f"no such folder: {fixed}")
    server = ThreadingHTTPServer((a.host, a.port), make_handler(fixed, a.base))
    print(f"live view on http://localhost:{a.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
