#!/usr/bin/env bash
# One llm validation campaign, written to runs/validation/llm_N with N the next free number.
# Run from anywhere:  bash ~/Rutgers/hpc/mech_llm/validate.sh
# Extra run_campaign.py options may follow, for example --yes to skip the approval screen.
cd "$(dirname "$0")" || exit 1
source cad-env/bin/activate || exit 1

n=1
while [ -e "runs/validation/llm_$n" ]; do n=$((n + 1)); done
echo "Writing to runs/validation/llm_$n"

python run_campaign.py "An aluminum 6061 wall bracket. It bolts to a wall with two M6 holes and carries a 200 N downward load 80 mm out from the wall. It must fit within 100 x 60 x 60 mm, weigh under 150 g, deflect under 0.5 mm and have a safety factor of at least 2." \
  --mode llm -n 1 --goal 1 --rounds 1 \
  --spending '{"usd": 0.30, "cpu_hours": 1.25, "gpu_hours": 0.9}' \
  --workdir "runs/validation/llm_$n" "$@"
