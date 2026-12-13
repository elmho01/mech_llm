"""What the local model cost a campaign: its tokens, the electricity its GPU time used, and what the same tokens
would have cost on the cloud API. For the dashboard (live_view.py) and for reports. Nothing is limited on it.

    python local_cost.py RUN_FOLDER          one run (reads RUN_FOLDER/run.json, written by exec_campaign)
    python local_cost.py --run-id NAME       by run_id, from the ledger

Energy is the local model's GPU time in the ledger (gpu_s: Ollama's compute time, or the call's wall time on a
backend that does not report it, see gpu_basis) times the watts in llm_config.json "local_power". The API price
is each call's input and output tokens at the listed price of each compare model (llm.price), call by call, so
a long prompt is priced as the API would price it. Local prompts are not cached, so no cache discount is assumed.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import threading

import ledger
import llm

DEFAULTS = {"gpu_watts": 350, "host_watts": 100, "usd_per_kwh": 0.23,
            "compare_models": ["claude-haiku-5-5", "claude-sonnet-5-5"]}


def settings():
    """llm_config.json "local_power" over the defaults; compare models without a listed price are dropped."""
    s = {**DEFAULTS, **{k: v for k, v in (llm.config().get("local_power") or {}).items() if not k.startswith("_")}}
    prices = llm.config().get("prices_usd_per_mtok") or {}
    s["compare_models"] = [m for m in s["compare_models"] if m in prices]
    return s


def run_info(run_dir):
    """{"run_id", "ledger"} from <run folder>/run.json, or None for a run from before it was written."""
    try:
        info = json.loads((pathlib.Path(run_dir) / "run.json").read_text())
        return info if info.get("run_id") else None
    except (OSError, ValueError):
        return None


class LedgerTail:
    """The model-call rows of a ledger, read once and then only what was added since (the ledger is shared by
    every run and only grows). Safe to call from several threads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.files = {}                         # path -> [offset, rows, file id]

    def rows(self, path):
        path = pathlib.Path(path)
        with self.lock:
            try:
                st = path.stat()
            except OSError:
                return []
            entry = self.files.get(path)
            if entry is None or entry[2] != (st.st_dev, st.st_ino) or st.st_size < entry[0]:
                entry = self.files[path] = [0, [], (st.st_dev, st.st_ino)]      # new, replaced or cut: start over
            if st.st_size > entry[0]:
                with open(path, "rb") as f:
                    f.seek(entry[0])
                    chunk = f.read(st.st_size - entry[0])
                end = chunk.rfind(b"\n") + 1                 # a row still being written waits for next time
                for line in chunk[:end].splitlines():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row.get("kind") == "llm":
                        entry[1].append(row)
                entry[0] += end
            return list(entry[1])


def estimate(rows, cfg=None):
    """The local model's spend in `rows` (any ledger rows; only model calls count), priced two ways."""
    cfg = cfg or settings()
    watts = float(cfg["gpu_watts"]) + float(cfg["host_watts"])
    local = [r for r in rows if r.get("kind") == "llm" and r.get("placement") == "local"]
    cloud = [r for r in rows if r.get("kind") == "llm" and r.get("placement") == "cloud"]

    def add(t, r):
        t["calls"] += 1
        t["failed"] += not r.get("ok", True)
        t["input_tokens"] += r.get("input_tokens") or 0
        t["output_tokens"] += r.get("output_tokens") or 0
        t["gpu_s"] += r.get("gpu_s") or 0.0
        t["wall_timed"] += r.get("gpu_basis") == "wall"
        for m in cfg["compare_models"]:
            t["api_usd"][m] += llm.price(m, r.get("input_tokens") or 0, r.get("output_tokens") or 0)

    def blank():
        return {"calls": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0, "gpu_s": 0.0, "wall_timed": 0,
                "api_usd": {m: 0.0 for m in cfg["compare_models"]}}

    def priced(t):
        kwh = t["gpu_s"] / 3600 * watts / 1000
        tokens = t["input_tokens"] + t["output_tokens"]
        return {**t, "tokens": tokens, "kwh": round(kwh, 6), "power_usd": round(kwh * cfg["usd_per_kwh"], 6),
                "gpu_s": round(t["gpu_s"], 1),
                "output_tok_per_s": round(t["output_tokens"] / t["gpu_s"], 1) if t["gpu_s"] else None,
                "api_usd": {m: round(v, 6) for m, v in t["api_usd"].items()}}

    total, by_role = blank(), {}
    for r in local:
        add(total, r)
        add(by_role.setdefault(r.get("role") or "?", blank()), r)
    return {**priced(total), "by_role": {k: priced(v) for k, v in sorted(by_role.items())},
            "cloud_usd": round(sum(r.get("usd") or 0.0 for r in cloud), 6),
            "settings": {"gpu_watts": cfg["gpu_watts"], "host_watts": cfg["host_watts"],
                         "usd_per_kwh": cfg["usd_per_kwh"]}}


def for_run(run_dir=None, run_id=None, tail=None):
    """The estimate for one run: its run_id from run.json (or given), its planning rows included (run_id
    <name>_plan). None when the run has no run.json and no run_id was given."""
    ledger_path = ledger.path()
    if run_id is None:
        info = run_info(run_dir)
        if info is None:
            return None
        run_id, ledger_path = info["run_id"], info.get("ledger") or ledger_path
    rows = (tail or LedgerTail()).rows(ledger_path)
    mine = [r for r in rows if r.get("run_id") in (run_id, f"{run_id}_plan")]
    return {"run_id": run_id, **estimate(mine)}


def report(e):
    s = e["settings"]
    lines = [f"run {e['run_id']}: local model {e['tokens']:,} tokens ({e['input_tokens']:,} in, "
             f"{e['output_tokens']:,} out) in {e['calls']} calls, {e['gpu_s'] / 60:.1f} min GPU compute",
             f"  power: {e['kwh']:.4f} kWh = ${e['power_usd']:.4f} at {s['gpu_watts'] + s['host_watts']} W and "
             f"${s['usd_per_kwh']}/kWh"]
    for m, usd in e["api_usd"].items():
        lines.append(f"  same tokens on {m}: ${usd:.4f}")
    for role, t in e["by_role"].items():
        lines.append(f"  {role:10s} {t['tokens']:>10,} tok  {t['gpu_s']:8.1f} s  power ${t['power_usd']:.4f}")
    if e["wall_timed"]:
        lines.append(f"  {e['wall_timed']} call(s) timed by wall time (openai backend): their energy is overstated")
    lines.append(f"  cloud models actually spent ${e['cloud_usd']:.4f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Local model cost of a campaign: power against API price.")
    ap.add_argument("run_folder", nargs="?")
    ap.add_argument("--run-id")
    a = ap.parse_args()
    if not (a.run_folder or a.run_id):
        ap.error("give a run folder or --run-id")
    e = for_run(a.run_folder, a.run_id)
    if e is None:
        raise SystemExit(f"no run.json in {a.run_folder} (a run from before it was written): use --run-id")
    print(report(e))


if __name__ == "__main__":
    main()
