import json, sys, datetime, pathlib, httpx, cadquery
from builder_llm import MODEL

BASE = "http://localhost:11434"

def write_run_config(path="runs/run_config.json", **extra):
    tags = httpx.get(f"{BASE}/api/tags", timeout=10).json()["models"]
    want = MODEL if ":" in MODEL else MODEL + ":latest"
    digest = next((m["digest"] for m in tags if m["name"] == want), None)
    cfg = {"ts": datetime.datetime.now().isoformat(timespec="seconds"),
           "model": MODEL, "model_digest": digest,
           "ollama_version": httpx.get(f"{BASE}/api/version", timeout=10).json()["version"],
           "cadquery": cadquery.__version__, "python": sys.version.split()[0], **extra}
    pathlib.Path(path).parent.mkdir(exist_ok=True)
    pathlib.Path(path).write_text(json.dumps(cfg, indent=2))
    return cfg