"""Tests feedback items 2 to 4 with standard campaigns and a fake Ollama server: python experiments/test_checks.py

The campaigns are real (AuCaM, CAD, mesh, solver); only the model's replies are scripted. No GPU, API key or Ollama.
"""
import http.server
import json
import os
import pathlib
import sys
import tempfile
import threading
import traceback

KEY = "test-key-that-scripts-must-not-see"
if os.environ.get("ANTHROPIC_API_KEY") != KEY:          # start again with a fake key set, as a terminal would have it
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "ANTHROPIC_API_KEY": KEY})
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from campaign.aucam_run import AucamSession                                 # noqa: E402
from controller.rules_mode import RulesMode                                 # noqa: E402
from controller.static_mode import StaticMode                               # noqa: E402
from core import llm, scoring                                               # noqa: E402
from core.schemas import Box, JobSpec, Priorities, Requirements             # noqa: E402
from mesh_check import LEVELS, final_solve, judge, solve_at                 # noqa: E402
from stages.prepare import describe_faces                                   # noqa: E402

# the first lines of every good script: it fails if it can read the key, from its own environment or ours
SPY = f"""import os
try:
    ours = open("/proc/{os.getpid()}/environ", "rb").read()
except OSError:
    ours = b""
assert "ANTHROPIC_API_KEY" not in os.environ and b"{KEY}" not in ours, "the script can read the API key"
"""
BAD = "```python\nimport cadquery as cq\nresult = cq.Workplane().box(10, 10, 10).fillett(1)\n```"
JOB = JobSpec(design_id="d1", round=1, intent="test plate", prompt="Make a plate.", param_ranges=[], parent_ids=[],
              requirements=Requirements(
                  frame="", envelope=Box(x=[-100, 100], y=[-100, 100], z=[-100, 100]),
                  interfaces="one held 8 mm hole; load on the +x face", keep_out=[], load=[100, 0, 0],
                  material="steel_generic", max_disp_mm=1, max_mass_g=10000, min_safety_factor=2,
                  priorities=Priorities(mass=0.5, stiffness=0.5)))
RUNS = pathlib.Path(tempfile.mkdtemp(prefix="test_checks_"))
replies, asked, failed = [], [], []


class FakeOllama(http.server.BaseHTTPRequestHandler):
    """Answers /api/chat with the next scripted reply."""

    def do_POST(self):
        asked.append(self.rfile.read(int(self.headers["Content-Length"])))
        body = json.dumps({"message": {"content": replies.pop(0)}, "done_reason": "stop"}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def plate(height, y=0):
    """A 40 x 40 plate with an 8 mm hole: the Builder's reply, and the setup reply that holds the hole."""
    script = ("import cadquery as cq\nresult = cq.Workplane().box(40, 40, {0}).cut("
              "cq.Workplane().center(0, {1}).circle(4).extrude({0}, both=True))\n").format(height, y)
    made = {}
    exec(script, made)
    made["cq"].exporters.export(made["result"], str(RUNS / "plate.step"))
    faces = describe_faces(str(RUNS / "plate.step"))["faces"]
    hole = [f["face"] for f in faces if f["type"] == "Cylinder"]
    side = max((f for f in faces if f["type"] == "Plane"), key=lambda f: f["center_mm"][0])["face"]
    choice = {"support": {"faces": hole, "face_type": "Cylinder", "diameter_mm": 8},
              "load": {"faces": [side], "face_type": "Plane"}, "missing": [], "note": "test"}
    return f"```python\n{SPY}{script}```", json.dumps(choice)


def campaign(mode, name, *answers):
    """One standard campaign of one design: (status, reason, model calls)."""
    replies[:] = answers
    asked.clear()
    session = AucamSession(workdir=RUNS / name, mode=mode, name=name, settings={"cad_review_rounds": 0},
                           summary_path=str(RUNS / f"{name}_summary.txt"))
    result = session.run_round([JOB], workdir=RUNS / name, name=name).results["d1"]
    return result.status, result.reason, len(asked)


def say(line):
    print(line, file=SCREEN, flush=True)


def check(name, got, want):
    say(f"ok    {name}" if got == want else f"FAIL  {name}: want {want}, got {got}")
    if got != want:
        failed.append(name)


def main():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    llm.config()["backends"]["ollama"]["base_url"] = f"http://127.0.0.1:{server.server_port}"

    check("rules corrects a bad script",
          campaign(RulesMode, "rules", BAD, *plate(8)), ("success", None, 3))
    status, _, calls = campaign(StaticMode, "static", BAD)
    check("static stops after the bad script", (status, calls), ("failed", 1))
    check("long bore is rejected", campaign(StaticMode, "long", *plate(40)), ("failed", "long_bore", 2))
    check("cut hole is rejected", campaign(StaticMode, "cut", *plate(8, y=17)), ("failed", "cut_hole", 2))

    design = RUNS / "rules" / "d1"                       # the mesh check, on the design that passed
    record = final_solve(design, json.loads((design / "result.json").read_text()))
    verdict, passes, lines = judge([solve_at(record, level) for level in LEVELS],
                                   {key: getattr(JOB.requirements, key) for key in scoring.LIMIT_KEYS})
    say("\n".join(lines))                                 # the mesh table
    check(f"meets limits on the finest mesh ({verdict})", passes, "PASS")


if __name__ == "__main__":
    SCREEN = os.fdopen(os.dup(1), "w")                   # only results are shown here; all other output is logged
    log = os.open(RUNS / "log.txt", os.O_WRONLY | os.O_CREAT)
    os.dup2(log, 1)
    os.dup2(log, 2)
    try:
        main()
    except Exception as e:
        traceback.print_exc()
        failed.append("crash")
        say(f"FAIL  crashed: {type(e).__name__}: {str(e)[:150]}")
    say(("all passed" if not failed else f"{len(failed)} failed") + f" (details in {RUNS}/log.txt)")
    sys.exit(1 if failed else 0)
