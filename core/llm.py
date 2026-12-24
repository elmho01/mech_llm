"""The one LLM client. Every model call goes through complete(), and what it used is counted on the current meter.

Which model does which job is in settings/llm_config.json, by role and profile (hybrid, all_cloud, all_local). Cloud
calls read ANTHROPIC_API_KEY from the environment. Local calls use Ollama's /api/chat, which reports how long the model
computed: that is the call's GPU time.

Inside a campaign complete() asks AuCaM for a call workflow and waits for it (campaign/calls.py), so AuCaM starts,
budgets and charges every call.
"""
import contextlib
import functools
import http.client
import json
import os
import pathlib
import re
import socket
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


@functools.lru_cache(maxsize=None)
def config():
    return json.loads(CONFIG_PATH.read_text())


def role_settings(role, profile=None, **overrides):
    cfg = config()
    profile = profile or os.environ.get("MECH_LLM_PROFILE") or cfg["default_profile"]
    if profile not in cfg["profiles"]:
        raise ValueError(f"unknown profile {profile!r}; use one of {list(cfg['profiles'])}")
    if role not in cfg["profiles"][profile]:
        raise ValueError(f"unknown role {role!r} in profile {profile!r}")
    s = {**cfg["profiles"][profile][role], **{k: v for k, v in overrides.items() if v is not None}}
    backend = cfg["backends"][s["backend"]]
    s.setdefault("timeout_s", backend["timeout_s"])
    s.update(profile=profile, role=role, placement=backend["placement"])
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
    gpu_s: float = 0.0           # a local model's compute time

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
    return anthropic.Anthropic(timeout=timeout_s)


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
    compute_ns = (d.get("prompt_eval_duration") or 0) + (d.get("eval_duration") or 0)
    # without a thinking model's reasoning, so that extract_code finds the answer's code block first
    text = re.sub(r"^\s*<think>.*?</think>\s*", "", (d.get("message") or {}).get("content") or "", flags=re.S)
    return Reply(text=text, backend=s["backend"], model=s["model"],
                 input_tokens=d.get("prompt_eval_count") or 0, output_tokens=d.get("eval_count") or 0,
                 cache_write_tokens=0, cache_read_tokens=0, finish_reason=d.get("done_reason") or "stop",
                 gpu_s=compute_ns / 1e9)


SENDERS = {"anthropic": _send_anthropic, "ollama": _send_ollama}


def complete(role, messages, *, profile=None, backend=None, model=None,
             temperature=None, seed=None, schema=None, timeout_s=None):
    """Send chat messages ({"role", "content"}) for one pipeline role.

    schema: a pydantic model class or a JSON schema dict for structured output.
    backend, model: per-call override, for example from a controller launch context.
    timeout_s: time limit of this call in seconds; None keeps the backend's limit from llm_config.json.
    Raises on API errors and refusals. Every call, failed ones too, is written to the run's trace.jsonl (runlog.py).
    Inside a campaign the call runs as an AuCaM workflow; see calls.py for what is raised if it is not made.
    """
    s = role_settings(role, profile, backend=backend, model=model, timeout_s=timeout_s)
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
    """Send one call now, on this thread, and count what it used on the current meter."""
    local = s["placement"] == "local"
    send = SENDERS[config()["backends"][s["backend"]]["type"]]
    processes.check_stopped()                  # a call cut off before it started is not sent
    t0 = time.perf_counter()
    # while a local call runs, its elapsed time stands in for its GPU time; the measured time below replaces it
    elapsed = {"gpu_s": lambda: time.perf_counter() - t0} if local else {}
    try:
        with meter.live(**elapsed):
            reply = send(s, messages, temperature, seed, schema)
    except BaseException:              # a stopped call too: its time was spent
        if local:
            meter.book_row({"kind": "llm", "placement": "local", "gpu_s": time.perf_counter() - t0})
        raise
    reply.seconds = time.perf_counter() - t0
    if not local:   # priced by the configured ID; the reply may carry a longer one
        reply.usd = price(s["model"], reply.input_tokens, reply.output_tokens,
                          reply.cache_write_tokens, reply.cache_read_tokens)
    meter.book_row({"kind": "llm", "placement": s["placement"], "input_tokens": reply.input_tokens,
                    "output_tokens": reply.output_tokens, "cache_write_tokens": reply.cache_write_tokens,
                    "cache_read_tokens": reply.cache_read_tokens, "gpu_s": reply.gpu_s, "usd": reply.usd})
    if reply.finish_reason == "refusal":
        raise RuntimeError(f"{s['model']} refused the request")
    return reply
