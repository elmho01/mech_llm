"""Cost ledger: one JSON line per LLM call or tool run.

Tag rows without passing arguments around:
    with ledger.tags(run_id="pilot1", round=2, design_id="ab12"):
        ...
Tags follow asyncio tasks and asyncio.to_thread, but not a plain ThreadPoolExecutor.
"""
import contextlib
import contextvars
import datetime
import json
import os
import pathlib
import threading
from collections import defaultdict

_TAGS = contextvars.ContextVar("ledger_tags", default={})
_LOCK = threading.Lock()


def path():
    return pathlib.Path(os.environ.get("MECH_LLM_LEDGER", "runs/ledger.jsonl"))


@contextlib.contextmanager
def tags(**new):
    token = _TAGS.set({**_TAGS.get(), **{k: v for k, v in new.items() if v is not None}})
    try:
        yield
    finally:
        _TAGS.reset(token)


def write(kind, **fields):
    row = {"ts": datetime.datetime.now().isoformat(timespec="milliseconds"), "kind": kind,
           "run_id": os.environ.get("MECH_LLM_RUN", "adhoc"), "round": None, "design_id": None,
           **_TAGS.get(), **fields}
    line = json.dumps(row) + "\n"
    with _LOCK:
        path().parent.mkdir(parents=True, exist_ok=True)
        with open(path(), "a") as f:
            f.write(line)
    return row


def record_tool(stage, seconds, cores=1, ok=True, gpu=False):
    """CPU work. cpu_core_s is wall time x cores claimed, an upper estimate. gpu=True: the tool also
    held the GPU for that time."""
    seconds = float(seconds or 0.0)
    extra = {"gpu_s": round(seconds, 3)} if gpu else {}
    return write("tool", role=stage, seconds=round(seconds, 3),
                 cpu_core_s=round(seconds * cores, 3), ok=ok, **extra)


def rows(**match):
    if not path().exists():
        return []
    out = [json.loads(s) for s in path().read_text().splitlines() if s.strip()]
    return [r for r in out if all(r.get(k) == v for k, v in match.items())]


def total(selected):
    """The four cost columns plus dollars. Field names match schemas.Cost."""
    t = {"cloud_tokens": 0, "local_tokens": 0, "cpu_core_s": 0.0, "gpu_s": 0.0, "usd": 0.0}
    for r in selected:
        if r["kind"] == "llm":
            n = sum(r.get(k, 0) for k in
                    ("input_tokens", "cache_write_tokens", "cache_read_tokens", "output_tokens"))
            t["cloud_tokens" if r["placement"] == "cloud" else "local_tokens"] += n
        for k in ("cpu_core_s", "gpu_s", "usd"):
            t[k] += r.get(k, 0.0)
    return {k: round(v, 8) if isinstance(v, float) else v for k, v in t.items()}


def totals(**match):
    return total(rows(**match))


def summary(**match):
    groups = defaultdict(list)
    for r in rows(**match):
        groups[(r["role"], r.get("model") or "-")].append(r)
    head = f"{'role':12s} {'model':20s} {'n':>5s} {'fail':>4s} {'cloud_tok':>10s} {'local_tok':>10s} {'cpu_s':>9s} {'gpu_s':>9s} {'usd':>10s}"
    lines = [head]
    for (role, model), g in sorted(groups.items()) + [(("TOTAL", ""), rows(**match))]:
        t = total(g)
        lines.append(f"{role:12s} {model[:20]:20s} {len(g):5d} {sum(not r.get('ok', True) for r in g):4d} "
                     f"{t['cloud_tokens']:10d} {t['local_tokens']:10d} {t['cpu_core_s']:9.1f} "
                     f"{t['gpu_s']:9.1f} {t['usd']:10.5f}")
    return "\n".join(lines)
