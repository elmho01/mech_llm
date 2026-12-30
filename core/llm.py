"""The one LLM client. Every model call goes through complete(), and what it used is counted by meter.py.

Which model does which job is in settings/llm_config.json, by role. Cloud calls use ANTHROPIC_API_KEY, which is
taken out of the environment when this module is imported (_take_api_key). Local calls use Ollama's /api/chat.

Inside a campaign complete() asks AuCaM for a call workflow and waits for it (campaign/calls.py), so AuCaM starts,
budgets and charges every call.
"""
import contextlib
import ctypes
import functools
import http.client
import json
import os
import pathlib
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from campaign import calls
from core import meter
from core import runlog
from core import processes

CONFIG_PATH = pathlib.Path(os.environ.get("MECH_LLM_CONFIG",
                                          pathlib.Path(__file__).parent.parent / "settings" / "llm_config.json"))


def _take_api_key():
    """The API key, moved out of the environment so that no program started from here inherits it. The CAD scripts are
    written by a model and run as this user, so on Linux this also closes this process's /proc files to them: the
    environment it started with, which still holds the key, can be read there."""
    key = os.environ.pop("ANTHROPIC_API_KEY", None)
    if key and sys.platform == "linux":
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)        # 4 is PR_SET_DUMPABLE, set to 0
    return key


API_KEY = _take_api_key()           # on import, before any program is started


@functools.lru_cache(maxsize=None)
def config():
    return json.loads(CONFIG_PATH.read_text())


def role_settings(role, **overrides):
    cfg = config()
    if role not in cfg["roles"]:
        raise ValueError(f"unknown role {role!r}")
    s = {**cfg["roles"][role], **{k: v for k, v in overrides.items() if v is not None}}
    backend = cfg["backends"][s["backend"]]
    s.setdefault("timeout_s", backend["timeout_s"])
    s.update(role=role, placement=backend["placement"])
    if s["placement"] == "cloud" and s["model"] not in cfg["prices_usd_per_mtok"]:
        raise ValueError(f"no price listed for cloud model {s['model']!r}")
    return s


@dataclass
class Reply:
    text: str
    backend: str
    model: str
    input_tokens: int
    output_tokens: int          # includes thinking tokens on cloud models
    cache_write_tokens: int
    cache_read_tokens: int
    finish_reason: str
    seconds: float = 0.0
    usd: float = 0.0

    def json(self):
        """Parse the reply as one JSON object, ignoring any <think> block or code fence."""
        text = re.sub(r"<think>.*?</think>", "", self.text, flags=re.S)
        return json.loads(text[text.index("{"):text.rindex("}") + 1])


def price(model, input_tokens, output_tokens, cache_write=0, cache_read=0):
    p = config()["prices_usd_per_mtok"][model]
    usd = (input_tokens * p["input"] + output_tokens * p["output"]
           + cache_write * p["cache_write"] + cache_read * p["cache_read"]) / 1e6
    if input_tokens + cache_write + cache_read > p.get("long_prompt_over", float("inf")):
        usd *= p["long_prompt_multiplier"]
    return usd


@functools.lru_cache(maxsize=None)
def _client(timeout_s):
    import anthropic
    return anthropic.Anthropic(api_key=API_KEY, timeout=timeout_s)


def _send_anthropic(s, messages, temperature, seed, schema):
    # The 5.5 models take no temperature, and the API has no seed, so neither is sent.
    from anthropic import transform_schema
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    kw = {"model": s["model"], "max_tokens": s["max_tokens"],
          "messages": [m for m in messages if m["role"] != "system"]}
    if system:
        kw["system"] = system
    out = {}
    if s.get("effort"):
        out["effort"] = s["effort"]
    if schema is not None:
        out["format"] = {"type": "json_schema", "schema": transform_schema(schema)}
    if out:
        kw["output_config"] = out
    r = _client(s["timeout_s"]).messages.create(**kw)
    u = r.usage
    return Reply(text="".join(b.text for b in r.content if b.type == "text"),
                 backend=s["backend"], model=r.model,
                 input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                 cache_write_tokens=u.cache_creation_input_tokens or 0,
                 cache_read_tokens=u.cache_read_input_tokens or 0,
                 finish_reason=r.stop_reason)


def _read_stoppable(request, timeout):
    """urlopen and read the JSON reply, over a connection a stop can shut down (processes.py). Ollama sees the client
    leave and drops the request."""
    held = []

    def cut():
        for sock in held:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    class Connection(http.client.HTTPConnection):
        def connect(self):
            super().connect()
            held.append(self.sock)
            processes.check_stopped()

    class Handler(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(Connection, req)

    try:
        with processes.stoppable(cut):
            with urllib.request.build_opener(Handler).open(request, timeout=timeout) as r:
                return json.load(r)
    except urllib.error.HTTPError:
        raise
    except Exception:
        processes.check_stopped()                  # a connection that was cut is a stop, not a model failure
        raise


def _send_ollama(s, messages, temperature, seed, schema):
    """Ollama's own chat API. Its compute time is prompt_eval_duration + eval_duration (nanoseconds), without queueing or
    loading the model."""
    b = config()["backends"][s["backend"]]
    body = {"model": s["model"], "messages": messages, "stream": False}
    if not s["think"]:
        body["think"] = False
    options = {}
    if temperature is not None:
        options["temperature"] = temperature
    if seed is not None:
        options["seed"] = seed
    if s.get("max_tokens"):
        options["num_predict"] = s["max_tokens"]
    if options:
        body["options"] = options
    if schema is not None:
        body["format"] = schema
    request = urllib.request.Request(b["base_url"].rstrip("/") + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        d = _read_stoppable(request, s["timeout_s"])
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"ollama {e.code}: {e.read().decode(errors='replace')[:500]}") from e
    # without a thinking model's reasoning, so that extract_code finds the answer's code block first
    text = re.sub(r"^\s*<think>.*?</think>\s*", "", (d.get("message") or {}).get("content") or "", flags=re.S)
    return Reply(text=text, backend=s["backend"], model=s["model"],
                 input_tokens=d.get("prompt_eval_count") or 0, output_tokens=d.get("eval_count") or 0,
                 cache_write_tokens=0, cache_read_tokens=0, finish_reason=d.get("done_reason") or "stop")


SENDERS = {"anthropic": _send_anthropic, "ollama": _send_ollama}


def complete(role, messages, *, backend=None, model=None,
             temperature=None, seed=None, schema=None, timeout_s=None, think=True):
    """Send chat messages ({"role", "content"}) for one pipeline role.

    schema: a pydantic model class or a JSON schema dict for structured output.
    backend, model: per-call override, for example from a controller launch context.
    timeout_s: time limit of this call in seconds; None keeps the backend's limit from llm_config.json.
    think: False has a local model answer without reasoning first.
    Raises on API errors and refusals. Every call, failed ones too, is written to the run's trace.jsonl (runlog.py).
    Inside a campaign the call runs as an AuCaM workflow; see calls.py for what is raised if it is not made.
    """
    s = {**role_settings(role, backend=backend, model=model, timeout_s=timeout_s), "think": think}
    if schema is not None and not isinstance(schema, dict):
        schema = schema.model_json_schema()
    make = functools.partial(_call, s, messages, temperature, seed, schema)
    processes.check_stopped()                  # a stopped stage sends no further calls
    broker = calls.current()
    t0 = time.perf_counter()
    try:
        reply = make() if broker is None else broker.ask(s["placement"], role, make)
    except BaseException as e:          # a call that was not made or gave no answer is part of the record too
        runlog.llm_call(s, messages, temperature, seed, schema, time.perf_counter() - t0, error=e)
        raise
    runlog.llm_call(s, messages, temperature, seed, schema, time.perf_counter() - t0, reply=reply)
    return reply


def _call(s, messages, temperature, seed, schema):
    """Send one call now, on this thread, and count what it used."""
    local = s["placement"] == "local"
    send = SENDERS[config()["backends"][s["backend"]]["type"]]
    processes.check_stopped()                  # a call cut off before it started is not sent
    t0 = time.perf_counter()
    try:
        reply = send(s, messages, temperature, seed, schema)
    finally:                                   # a stopped or failed call counts too
        seconds = time.perf_counter() - t0
        meter.add(calls=1, call_s=seconds, local_s=seconds if local else 0)
    reply.seconds = seconds
    if not local:   # priced by the configured ID; the reply may carry a longer one
        reply.usd = price(s["model"], reply.input_tokens, reply.output_tokens,
                          reply.cache_write_tokens, reply.cache_read_tokens)
    taken = reply.input_tokens + reply.cache_write_tokens + reply.cache_read_tokens
    meter.add(input_tokens=taken, output_tokens=reply.output_tokens, usd=reply.usd,
              **{"local_tokens" if local else "cloud_tokens": taken + reply.output_tokens})
    if reply.finish_reason == "refusal":
        raise RuntimeError(f"{s['model']} refused the request")
    return reply
