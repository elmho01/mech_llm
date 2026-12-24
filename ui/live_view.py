"""Watch a campaign in the browser. The page only shows the run: you start, answer and stop it in the terminal.

    python -m ui.live_view                 follow the newest run under runs/ (start it before or during a run)
    python -m ui.live_view RUN_FOLDER      show one run (the folder given to run_campaign as workdir)

Then open http://localhost:8765. Click a tile for its error, reason, settings or picture. Under the board, a strip shows
the face selections and simulations as they arrive; when the run is over it holds the final simulation of each design
that meets every limit, best first.

Start it from the repository folder with the python the campaign uses: it draws the simulation pictures. page.html is
the page and board.py what it shows.
"""
import argparse
import json
import pathlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from ui import board

PAGE = pathlib.Path(__file__).with_name("page.html")


def find_run(fixed, base):
    """(session folder, the folder of its newest round), or (None, None). fixed: the folder given."""
    folder = fixed or board.newest_run(base)
    if folder is None:
        return None, None
    session = board.session_of(folder)
    return session, folder if fixed and fixed != session else board.round_of(session)


def page_state(session, run_dir, painter):
    """Everything the page shows, as one dict."""
    if run_dir and (run_dir / "events.txt").is_file():
        state = board.build_state(run_dir, painter)
    else:
        state = {"run": None, "rows": [], "log": [], "message":
                 "No run yet: start one in the terminal." if session is None else
                 "No round yet (planning, or it did not start): see the output below."}
    state["ui"] = board.session_state(session)
    return state


def make_handler(fixed, base, painter):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            session, run_dir = find_run(fixed, base)
            if url.path == "/":
                self.send(200, "text/html; charset=utf-8", PAGE.read_bytes())
            elif url.path == "/state":
                try:
                    body = json.dumps(page_state(session, run_dir, painter), default=str)
                except Exception as e:          # a half-written file: the page asks again next second
                    self.send(500, "text/plain", repr(e).encode())
                else:
                    self.send(200, "application/json", body.encode())
            elif url.path == "/img" and run_dir:
                self.send_picture(run_dir.resolve(), parse_qs(url.query).get("p", [""])[0])
            else:
                self.send(404, "text/plain", b"not found")

        def send_picture(self, root, name):
            """A picture of the run folder, and nothing outside it."""
            path = (root / name).resolve()
            if path.suffix == ".png" and path.is_relative_to(root) and path.is_file():
                self.send(200, "image/png", path.read_bytes())
            else:
                self.send(404, "text/plain", b"not found")

        def send(self, code, kind, body):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):           # no request log: the page asks every second
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Watch a campaign in the browser.")
    ap.add_argument("run_folder", nargs="?", help="one run folder (default: follow the newest run)")
    ap.add_argument("--base", default="runs", help="where runs are looked for")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 shows it to other machines on your network")
    a = ap.parse_args()
    fixed = pathlib.Path(a.run_folder).resolve() if a.run_folder else None
    if fixed and not fixed.is_dir():
        ap.error(f"no such folder: {fixed}")
    server = ThreadingHTTPServer((a.host, a.port), make_handler(fixed, a.base, board.Painter()))
    print(f"live view on http://localhost:{a.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
