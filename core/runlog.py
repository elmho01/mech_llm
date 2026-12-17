"""trace.jsonl: the one complete record of a run, in the run (session) folder.

The other logs (events.txt, decisions.jsonl, controller/, schedule.jsonl, stages/, attempts.jsonl, ledger.csv) stay as
they are. This file adds what they leave out, one JSON object per line, in the order things happened:

    run_start, request          the mode, rules, value table and spending limits the run began with, and the request
    llm_call                    every model call: role, model, the full messages, the raw reply or the error
    typed, question, answer     every line you typed and every question you were asked, with what was answered
    launch, stage_result        every stage launch with its hint and settings, and how it ended
    cad_gate, mass_check, cad_look, cad_rebuild, cad_review, cad_review_skipped     the checks on a design
    face_setup, simulation      the setup agent's attempts with what code found; the mesh and solver checks
    controller_call_dropped, goal_check, design_settled, round_end, session_end     choices code makes on its own
    evolution_advice, start_design, approvals, reply_rejected, ...                  between rounds and planning

Pictures in a model call are written as their SHA-1 and size, not their data. No key is ever written.
Writing here never stops a run: a line that cannot be written is reported once on stderr.
"""
import contextlib
import contextvars
import datetime
import hashlib
import json
import pathlib
import sys
import threading

NAME = "trace.jsonl"
_path = None
_told = False
_lock = threading.Lock()
_ABOUT = contextvars.ContextVar("mech_llm_runlog", default={})


def start(folder):
    """From now on, this process writes to <folder>/trace.jsonl."""
    global _path, _told
    _told = False
    try:
        folder = pathlib.Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        _path = folder / NAME
    except OSError as e:
        _path = None
        _complain(e)


def _complain(e):
    global _told
    if not _told:
        _told = True
        print(f"trace log: a line could not be written ({e!r}); the run goes on", file=sys.stderr)


@contextlib.contextmanager
def about(**ids):
    """Lines written inside the block (on this thread or task) carry these fields, such as design_id and stage."""
    token = _ABOUT.set({**_ABOUT.get(), **ids})
    try:
        yield
    finally:
        _ABOUT.reset(token)


def run_about(ids, fn):
    """fn() with about(**ids): for work handed to another thread."""
    with about(**ids):
        return fn()


def write(kind, /, **fields):
    """One line. Does nothing outside a run."""
    if _path is None:
        return
    try:
        row = {"ts": datetime.datetime.now().isoformat(timespec="milliseconds"), "kind": kind, **_ABOUT.get(), **fields}
        line = json.dumps(row, default=str) + "\n"
        with _lock, open(_path, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception as e:
        _complain(e)


def _block(block):
    """A message block with picture data replaced by what identifies it."""
    if isinstance(block, dict) and block.get("type") == "image":
        data = str((block.get("source") or {}).get("data") or "")
        return {"type": "image", "sha1": hashlib.sha1(data.encode()).hexdigest(), "base64_chars": len(data)}
    return block


def llm_call(settings, messages, temperature, seed, schema, seconds, reply=None, error=None):
    """One model call, answered or not. settings: llm.role_settings() of the call. seconds: as the caller saw it,
    waiting for AuCaM to start it included."""
    if _path is None:
        return
    try:
        sent = [{**m, "content": [_block(b) for b in m["content"]]} if isinstance(m.get("content"), list) else m
                for m in messages]
        out = {k: settings.get(k) for k in ("role", "profile", "backend", "model", "placement", "max_tokens",
                                             "effort", "timeout_s")}
        out.update(temperature=temperature, seed=seed, schema=(schema or {}).get("title"), seconds=round(seconds, 2),
                   messages=sent, error=None if error is None else f"{type(error).__name__}: {error}"[:2000])
        if reply is not None:
            out.update(reply=reply.text, finish_reason=reply.finish_reason, input_tokens=reply.input_tokens,
                       output_tokens=reply.output_tokens, usd=round(reply.usd, 8))
    except Exception as e:
        return _complain(e)
    write("llm_call", **out)
