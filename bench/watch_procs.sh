#!/usr/bin/env bash
# Live view of what a campaign is running: the stage subprocesses by kind, the loaded model and the GPU.
# Usage: bash bench/watch_procs.sh [seconds between updates]      (Ctrl-C to stop)
# Only python processes are counted: each flow task also has a bash wrapper whose command line names the same harness.
every=${1:-2}
while true; do
  clear
  date +%T
  echo "-- stage subprocesses (cad, cadcheck, faces, inp, mesh, solver, view, result) --"
  ps -eo comm,args | awk '$1 ~ /^python/ && /_harness\.py/ { match($0, /[a-z]+_harness/); n[substr($0, RSTART, RLENGTH)]++; found = 1 }
                          END { for (k in n) print n[k], k; if (!found) print "none" }'
  echo "-- local model --"
  ollama ps 2>/dev/null || echo "ollama not reachable"
  echo "-- GPU (utilisation, memory used, memory total) --"
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "no nvidia-smi"
  sleep "$every"
done
