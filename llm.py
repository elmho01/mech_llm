"""The one LLM client. Every call goes through complete() and is written to the ledger.

Backend and model come from llm_config.json, by role. Choose the placement with
MECH_LLM_PROFILE=hybrid | all_cloud | all_local (or profile=...).
The cloud backend reads ANTHROPIC_API_KEY from the environment.
"""
import functools, json, os, pathlib, re, time
from dataclasses import dataclass

import ledger

CONFIG_PATH = pathlib.Path(os.environ.get("MECH_LLM_CONFIG",
                                          pathlib.Path(__file__).parent / "llm_config.json"))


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
    s.update(profile=profile, role=role, placement=cfg["backends"][s["backend"]]["placement"])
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

    @property
    def prompt_tokens(self):
        return self.input_tokens

    @property
    def completion_tokens(self):
        return self.output_tokens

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
def _client(name):
    b = config()["backends"][name]
    if b["type"] == "anthropic":
        import anthropic
        return anthropic.Anthropic(timeout=b["timeout_s"])
    import openai
    return openai.OpenAI(base_url=b["base_url"], api_key=b["api_key"], timeout=b["timeout_s"])


def _timed(client, s):
    """The cached client, with this call's own time limit when the role settings carry one (timeout_s)."""
    return client.with_options(timeout=s["timeout_s"]) if s.get("timeout_s") else client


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
    r = _timed(_client(s["backend"]), s).messages.create(**kw)
    u = r.usage
    return Reply(text="".join(b.text for b in r.content if b.type == "text"),
                 backend=s["backend"], model=r.model,
                 input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                 cache_write_tokens=u.cache_creation_input_tokens or 0,
                 cache_read_tokens=u.cache_read_input_tokens or 0,
                 finish_reason=r.stop_reason)


def _send_openai(s, messages, temperature, seed, schema):
    kw = {"model": s["model"], "messages": messages}
    if temperature is not None:
        kw["temperature"] = temperature
    if seed is not None:
        kw["seed"] = seed
    if s.get("max_tokens"):
        kw["max_tokens"] = s["max_tokens"]
    if schema is not None:
        kw["response_format"] = {"type": "json_schema", "json_schema": {
            "name": schema.get("title", "reply"), "schema": schema}}
    r = _timed(_client(s["backend"]), s).chat.completions.create(**kw)
    c = r.choices[0]
    return Reply(text=c.message.content or "", backend=s["backend"], model=s["model"],
                 input_tokens=r.usage.prompt_tokens, output_tokens=r.usage.completion_tokens,
                 cache_write_tokens=0, cache_read_tokens=0, finish_reason=c.finish_reason)


def complete(role, messages, *, profile=None, backend=None, model=None,
             temperature=None, seed=None, schema=None, timeout_s=None):
    """Send chat messages ({"role", "content"}) for one pipeline role.

    schema: a pydantic model class or a JSON schema dict for structured output.
    backend, model: per-call override, for example from a controller launch context.
    timeout_s: time limit of this call in seconds; None keeps the backend's limit from llm_config.json.
    Raises on API errors and refusals. Failed calls are logged too.
    """
    s = role_settings(role, profile, backend=backend, model=model)
    if timeout_s is not None:
        s["timeout_s"] = timeout_s
    if schema is not None and not isinstance(schema, dict):
        schema = schema.model_json_schema()
    local = s["placement"] == "local"
    kind = config()["backends"][s["backend"]]["type"]
    send = _send_anthropic if kind == "anthropic" else _send_openai
    base = dict(role=role, profile=s["profile"], backend=s["backend"], placement=s["placement"],
                temperature=temperature if local else None, seed=seed if local else None)
    t0 = time.perf_counter()
    try:
        reply = send(s, messages, temperature, seed, schema)
    except Exception as e:
        dt = time.perf_counter() - t0
        ledger.write("llm", **base, model=s["model"], ok=False, error=repr(e)[:500],
                     seconds=round(dt, 3), input_tokens=0, output_tokens=0,
                     cache_write_tokens=0, cache_read_tokens=0,
                     gpu_s=round(dt, 3) if local else 0.0, usd=0.0)
        raise
    reply.seconds = time.perf_counter() - t0
    if not local:   # priced by the configured ID; the reply may carry a longer one
        reply.usd = price(s["model"], reply.input_tokens, reply.output_tokens,
                          reply.cache_write_tokens, reply.cache_read_tokens)
    refused = reply.finish_reason == "refusal"
    ledger.write("llm", **base, model=s["model"], ok=not refused, finish_reason=reply.finish_reason,
                 seconds=round(reply.seconds, 3),
                 input_tokens=reply.input_tokens, output_tokens=reply.output_tokens,
                 cache_write_tokens=reply.cache_write_tokens,
                 cache_read_tokens=reply.cache_read_tokens,
                 # wall time of the call: includes queueing and model load, and
                 # counts overlapping calls separately
                 gpu_s=round(reply.seconds, 3) if local else 0.0, usd=round(reply.usd, 8))
    if refused:
        raise RuntimeError(f"{s['model']} refused the request")
    return reply
