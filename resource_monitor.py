# resource_monitor.py
"""CPU and GPU use right now, split three ways, for live_view.py. Standard library and nvidia-smi, Linux only.

  campaign     the process running the campaign (<run folder>/campaign.pid) and every process it
               started: CAD scripts, meshing, CalculiX, the GPU solver
  local model  Ollama and its runner. It counts whoever asked it, the campaign or not
  other        the rest of the machine

It only reads /proc and nvidia-smi. One sample a second; the last 5 minutes are kept in memory. The card's power
draw (whole card, watts) is kept too: live_view.py shows it next to the gpu_watts the local-model cost estimate
assumes (llm_config.json local_power).
"""
from __future__ import annotations

import collections
import os
import pathlib
import subprocess
import threading
import time

HISTORY = 300
HZ = os.sysconf("SC_CLK_TCK")
PAGE_MB = os.sysconf("SC_PAGE_SIZE") / 2 ** 20


def processes():
    """{pid: (parent pid, name, CPU ticks, resident MB)}. The ticks include children that have
    ended and been collected, so a short CalculiX run between two samples is not lost."""
    out = {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            stat = pathlib.Path(f"/proc/{entry.name}/stat").read_text(errors="replace")
            resident = int(pathlib.Path(f"/proc/{entry.name}/statm").read_text().split()[1])
            name = stat[stat.index("(") + 1:stat.rindex(")")]
            f = stat[stat.rindex(")") + 2:].split()          # f[0] is field 3 of proc(5)
            out[int(entry.name)] = (int(f[1]), name, sum(map(int, f[11:15])), resident * PAGE_MB)
        except (OSError, ValueError, IndexError):            # it ended while being read
            continue
    return out


def tree(procs, roots):
    """The roots and everything they started."""
    children = collections.defaultdict(list)
    for pid, p in procs.items():
        children[p[0]].append(pid)
    found, todo = set(), [r for r in roots if r in procs]
    while todo:
        pid = todo.pop()
        if pid not in found:
            found.add(pid)
            todo += children[pid]
    return found


def machine_ticks():
    """Busy CPU ticks of the whole machine since boot."""
    f = list(map(int, pathlib.Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]))
    return sum(f) - f[3] - f[4]                              # less idle and iowait


def machine_ram_gb():
    """(used, total)"""
    kb = {}
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        kb[key] = int(value.split()[0])
    return (kb["MemTotal"] - kb["MemAvailable"]) / 2 ** 20, kb["MemTotal"] / 2 ** 20


def _smi(query):
    p = subprocess.run(["nvidia-smi", "--id=0", query, "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=10, check=True)
    return [[x.strip() for x in line.split(",")] for line in p.stdout.splitlines() if line.strip()]


def gpu_use(campaign, model):
    """The card now: {"busy": %, "total_gb": n, "watts": draw or None, "memory": [campaign, model, other] in GB},
    or None."""
    try:
        card = _smi("--query-gpu=memory.total,memory.used,utilization.gpu,power.draw")[0]
        total, used, busy = map(float, card[:3])
        apps = _smi("--query-compute-apps=pid,used_memory")
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    try:
        watts = float(card[3])
    except (ValueError, IndexError):                         # "[N/A]" on cards that do not report it
        watts = None
    ours = theirs = 0.0
    for row in apps:
        try:
            pid, mb = int(row[0]), float(row[1])
        except (ValueError, IndexError):                     # "[N/A]"
            continue
        if pid in campaign:
            ours += mb
        elif pid in model:
            theirs += mb
    return {"busy": busy, "total_gb": total / 1024, "watts": watts,
            "memory": [ours / 1024, theirs / 1024, max(0.0, used - ours - theirs) / 1024]}


def campaign_pid(run_dir):
    try:
        return int((pathlib.Path(run_dir) / "campaign.pid").read_text())
    except (OSError, ValueError, TypeError):
        return None


class Monitor:
    def __init__(self, run_dir):
        """run_dir: a function giving the run folder on show, or None."""
        self.run_dir = run_dir
        self.history = collections.deque(maxlen=HISTORY)
        self.now, self.error = {}, None
        self.last = None                                     # (time, campaign pid, ticks)
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                self.sample()
                self.error = None
            except Exception as e:                           # a monitor must never stop the page
                self.error = repr(e)
            time.sleep(1)

    def sample(self):
        at = time.monotonic()
        procs = processes()
        run = self.run_dir()
        root = campaign_pid(run) if run else None
        ours = tree(procs, [root])
        model = tree(procs, [pid for pid, p in procs.items() if p[1].startswith("ollama")]) - ours
        ticks = (machine_ticks(), sum(procs[p][2] for p in ours), sum(procs[p][2] for p in model))
        last, self.last = self.last, (at, root, ticks)
        if last is None:                                     # use is the change between two samples
            return

        def cores(i):
            return max(0.0, (ticks[i] - last[2][i]) / HZ / (at - last[0]))

        mine = cores(1) if root == last[1] else 0.0
        theirs = cores(2)
        gpu = gpu_use(ours, model)
        used, total = machine_ram_gb()
        with self.lock:
            self.history.append({"cpu": [round(mine, 2), round(theirs, 2),
                                         round(max(0.0, cores(0) - mine - theirs), 2)],
                                 "gpu": [round(x, 2) for x in gpu["memory"]] if gpu else None,
                                 "busy": gpu["busy"] if gpu else None,
                                 "watts": gpu["watts"] if gpu else None})
            self.now = {"running": bool(ours), "gpu_total_gb": round(gpu["total_gb"], 1) if gpu else None,
                        "campaign_ram_gb": round(sum(procs[p][3] for p in ours) / 1024, 2),
                        "model_ram_gb": round(sum(procs[p][3] for p in model) / 1024, 2),
                        "ram_used_gb": round(used, 1), "ram_total_gb": round(total, 1)}

    def snapshot(self):
        with self.lock:
            return {"cores": os.cpu_count(), "size": HISTORY, "error": self.error, **self.now,
                    "history": list(self.history)}
