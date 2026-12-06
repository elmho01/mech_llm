# par_test.py
import json, time, threading, urllib.request

MODEL = "qwen3.8:27b"
PROMPT = "Write a detailed explanation of how a cantilever beam deflects under load."
OPTS = {"num_ctx": 16384, "num_predict": 300, "temperature": 0.0, "seed": 1}

def call(out, i):
    body = json.dumps({"model": MODEL, "prompt": PROMPT, "stream": False,
                       "options": OPTS}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", body,
                                 {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req))
    out[i] = r["eval_count"] / (r["eval_duration"] / 1e9)

def phase(n):
    out = [0] * n
    ts = [threading.Thread(target=call, args=(out, i)) for i in range(n)]
    t0 = time.time()
    [t.start() for t in ts]; [t.join() for t in ts]
    wall = time.time() - t0
    print(f"{n} streams: per-stream tok/s {[round(x) for x in out]}, "
          f"wall {wall:.1f}s, aggregate ~{300 * n / wall:.0f} tok/s")

phase(1)   # warm-up, includes model load
phase(1)
phase(2)