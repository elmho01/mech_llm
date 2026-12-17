"""What the local model cost a run: its tokens, the electricity its GPU time used, and what the same tokens would
have cost on the cloud API. For the live view (live_view.py) and for reports. Nothing is limited on it.

    python -m core.local_cost RUN_FOLDER          reads RUN_FOLDER/ledger.csv, AuCaM's ledger (ledger.py)

For a round's own folder (round_1, ...) it reads the session's ledger and keeps that round's rows.

Energy is the GPU time AuCaM charged outside the simulations (the local model's compute time, as Ollama reports it)
times the watts in llm_config.json "local_power". The API price is each row's input and output tokens at the listed
price of each compare model (llm.price). Local prompts are not cached, so no cache discount is assumed.
"""
from __future__ import annotations

import argparse
import json
import pathlib

from campaign import ledger
from core import llm

DEFAULTS = {"gpu_watts": 350, "host_watts": 100, "usd_per_kwh": 0.23,
            "compare_models": ["claude-haiku-5-5", "claude-sonnet-5-5"]}


def settings():
    """llm_config.json "local_power" over the defaults; compare models without a listed price are dropped."""
    s = {**DEFAULTS, **{k: v for k, v in (llm.config().get("local_power") or {}).items() if not k.startswith("_")}}
    prices = llm.config().get("prices_usd_per_mtok") or {}
    s["compare_models"] = [m for m in s["compare_models"] if m in prices]
    return s


def estimate(rows, cfg=None):
    """The local model's spend in ledger rows, priced two ways, in total and by stage."""
    cfg = cfg or settings()
    watts = float(cfg["gpu_watts"]) + float(cfg["host_watts"])

    def blank():
        return {"input_tokens": 0, "output_tokens": 0, "gpu_s": 0.0,
                "api_usd": {m: 0.0 for m in cfg["compare_models"]}}

    def add(t, r, gpu_s):
        t["input_tokens"] += r["local_in_tokens"]
        t["output_tokens"] += r["local_out_tokens"]
        t["gpu_s"] += gpu_s
        for m in cfg["compare_models"]:
            t["api_usd"][m] += llm.price(m, r["local_in_tokens"], r["local_out_tokens"])

    def priced(t):
        kwh = t["gpu_s"] / 3600 * watts / 1000
        return {**t, "tokens": t["input_tokens"] + t["output_tokens"], "kwh": round(kwh, 6),
                "power_usd": round(kwh * cfg["usd_per_kwh"], 6), "gpu_s": round(t["gpu_s"], 1),
                "api_usd": {m: round(v, 6) for m, v in t["api_usd"].items()}}

    total, by_stage = blank(), {}
    for r in rows:
        gpu_s = 0.0 if r["stage"] == "solve" else r["gpu_hours"] * 3600     # a solve's GPU time is the solver's
        if not (gpu_s or r["local_in_tokens"] or r["local_out_tokens"]):
            continue
        add(total, r, gpu_s)
        add(by_stage.setdefault(r["stage"], blank()), r, gpu_s)
    return {**priced(total), "by_stage": {k: priced(v) for k, v in sorted(by_stage.items())},
            "cloud_usd": round(sum(r["usd"] for r in rows), 6),
            "settings": {"gpu_watts": cfg["gpu_watts"], "host_watts": cfg["host_watts"],
                         "usd_per_kwh": cfg["usd_per_kwh"]}}


def for_run(run_dir):
    """The estimate for a run folder, or None when it has no ledger."""
    run_dir = pathlib.Path(run_dir)
    rows = ledger.read(run_dir)
    if not rows:
        try:
            info = json.loads((run_dir / "run.json").read_text())
            rows = [r for r in ledger.read(info["session"]) if r["round"] == info["round"]]
        except (OSError, ValueError, KeyError, TypeError):
            return None
    return {"run": str(run_dir), **estimate(rows)} if rows else None


def report(e):
    s = e["settings"]
    lines = [f"{e['run']}: local model {e['tokens']:,} tokens ({e['input_tokens']:,} in, {e['output_tokens']:,} "
             f"out), {e['gpu_s'] / 60:.1f} min GPU compute",
             f"  power: {e['kwh']:.4f} kWh = ${e['power_usd']:.4f} at {s['gpu_watts'] + s['host_watts']} W and "
             f"${s['usd_per_kwh']}/kWh"]
    for m, usd in e["api_usd"].items():
        lines.append(f"  same tokens on {m}: ${usd:.4f}")
    for stage, t in e["by_stage"].items():
        lines.append(f"  {stage:10s} {t['tokens']:>10,} tok  {t['gpu_s']:8.1f} s  power ${t['power_usd']:.4f}")
    lines.append(f"  cloud models actually spent ${e['cloud_usd']:.4f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Local model cost of a run: power against API price.")
    ap.add_argument("run_folder")
    a = ap.parse_args()
    e = for_run(a.run_folder)
    if e is None:
        raise SystemExit(f"no ledger for {a.run_folder} (a run from before ledger.csv was written)")
    print(report(e))


if __name__ == "__main__":
    main()
