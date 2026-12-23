# How mech_llm fits together

One command runs a whole campaign: `python run_campaign.py "request"`. This page is the map; README.md has setup, options and output files; `campaign/CODE_STRUCTURE.md` shows what AuCaM does and what the code here does.

## The folders

| Folder | What is in it |
|---|---|
| `campaign/` | A session and its AuCaM campaigns (one per round), the budget and ledger |
| `controller/` | What follows each stage, and what starts next |
| `agents/` | The model-driven agents |
| `stages/` | Design, setup and solve |
| `ui/` | The browser page and the pictures |
| `core/` | Shared by all of the above |
| `bench/` | Solve-speed and process-stop checks, run by hand |
| `harnesses/`, `prompts/`, `settings/` | Subprocess scripts, model prompts, numbers and rules |

File names below are unique, so the folder is left out.

## The flow

```
run_campaign.py        request ──► planner.py ──► criteria + N job specs ──► you approve
      │
session.py             runs rounds: after each one evolution.py reviews it, you see what it would send
      │                and approve any change to the criteria or the defaults (defaults.py), and planner.py
      │                writes the next round's designs
      │
live_campaign.py       one AuCaM campaign per round, built from the settings as they are when the round starts;
      │                planning and the evolution agent between rounds are plain calls, booked in the ledger
      │
exec_campaign.py       a round inside it: one workflow per stage (design, setup, solve) and one per
      │                model call (calls.py), the caps from settings/value_table.json, the cost limits from
      │                budget.py. flow_bridge.py runs each subprocess of a stage as an AsyncFlow task, so a
      │                cancel kills it. stopper.py stops what is still running after a round ends
      │
campaign_controller.py AuCaM polls it; it launches every design, reads each stage record as it
      │                finishes, queues the next stage and decides what follows a failure or a solve
      │                who decides is set by the mode's column in settings/modes.csv (static, rules, mixed, llm)
      │                  (controller_calls.py asks the model; prompts/controller.md is what it is told,
      │                   controller_llm.py what it reads and may do)
      │
launch.py              what one stage does, as a plain function:
                         design  repair_loop.py  Builder writes CadQuery, tools.py gates the shape
                         setup   setup_agent.py  picks the support and load faces, code checks the pick
                         solve   sim_job.py      mesh_tool.py, tools.py, solver.py (CPU, torch-fem), results.py
                       each stage writes one record (stage_schemas.py); the last one gives the result (schemas.py)
```

The output of a run is in `runs/campaigns/<timestamp>/` (see README, "What a run writes").

## Read in this order

1. `run_campaign.py`: the command, from request to printed report.
2. `live_campaign.py` and `exec_campaign.py`: how a campaign is put together and run.
3. `settings/modes.csv` and `settings/modes.md`: what each mode does, rule by rule, side by side. Then the docstring at the top of `campaign_controller.py`: what the controller may do. The code under it is long; read it by section (launching, results, logging, reading the state, decision points, applying actions).
4. `launch.py`: the three stages.
5. `budget.py` and `ledger.py`: the costs, below.

## Where the costs are

| Thing | File |
|---|---|
| What AuCaM charged, one row per stage, in `<run folder>/ledger.csv`, and its totals in `budget.json` | `ledger.py` |
| CPU and GPU hours of a launch: what it claims (`settings/value_table.json`, block `claims`) times its run time, charged by AuCaM; a local model call nobody asked for reports the GPU time Ollama measured | `value_table.json`, `llm.py`, `meter.py` |
| Each model call of a campaign run as an AuCaM workflow | `calls.py`, `exec_campaign._run_call` |
| A running stage's or call's spend so far, reported to AuCaM every 2 s (also its heartbeat) | `meter.py`, `exec_campaign._watch` |
| The price of a cloud call (token prices per model) | `llm.py`, `settings/llm_config.json` |
| Local tokens: electricity cost (`local_power` watts and $/kWh) against the API price of the same tokens; never limited | `local_cost.py`, `settings/llm_config.json`, shown by `live_view.py` |
| Starting, answering and stopping a campaign from the browser | `live_view.py`, `live_control.py` |
| The limits of a campaign (enforced by AuCaM), what AuCaM says is spent, whether there is room for more | `budget.py`, `exec_campaign.build_spec` |
| The default limits (`settings/checks.json`, block `budget`) and the `--spending` option | `run_campaign.py` |
| The limits AuCaM enforces per stage | `settings/value_table.json`, block `limits` |
| What the cloud controller is told about the budget | `campaign_controller._budget()` |

## Where to change things

- **What a model is told:** `prompts/`, one file per model. `prompts/README.md` lists them.
- **Numbers, thresholds, modes, models:** `settings/`. `settings/README.md` lists what is where, including the rules that are code.
- **What the rules do after a failure:** `failure_rules.py`.
- **What the cloud controller sees and may do:** `controller_llm.py`.
- **The plain-language log lines:** `campaign_log.py`.
