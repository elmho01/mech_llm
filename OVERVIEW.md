# How mech_llm fits together

One command runs a whole campaign: `python run_campaign.py "request"`. This page is the map; README.md has setup, options and output files.

## The flow

```
run_campaign.py        request ──► planner.py ──► criteria + N job specs ──► you approve
      │
session.py             runs rounds: after each one evolution.py reviews it, you see what it would send
      │                and approve any change to the criteria or the defaults (defaults.py), and planner.py
      │                writes the next round's designs
      │
exec_campaign.py       builds the AuCaM campaign: one workflow per stage (design, setup, solve),
      │                the caps from settings/value_table.json, the cost limits from budget.py
      │
campaign_controller.py AuCaM polls it; it launches every design, reads each stage record as it
      │                finishes, queues the next stage and decides what follows a failure or a solve
      │                who decides is set by the mode's column in settings/modes.csv (static, rules, mixed, llm)
      │                  (controller_calls.py asks the model; prompts/controller.md is what it is told,
      │                   controller_llm.py what it reads and may do)
      │
stages.py              what one stage does, as a plain function:
                         design  repair_loop.py  Builder writes CadQuery, cad_tool.py gates the shape
                         setup   setup_agent.py  picks the support and load faces, code checks the pick
                         solve   sim_job.py      mesh_tool.py, inp_writer.py, solver.py / gpu_solver.py, results.py
                       each stage writes one record (stage_schemas.py); the last one gives the result (schemas.py)
```

The output of a run is in `runs/campaigns/<timestamp>/` (see README, "What a run writes").

## Read in this order

1. `run_campaign.py` (186 lines): the command, from request to printed report.
2. `exec_campaign.py` (282): how a campaign is put together and run.
3. `settings/modes.csv` and `settings/modes.md`: what each mode does, rule by rule, side by side. Then the docstring at the top of `campaign_controller.py`: what the controller may do. The code under it is long; read it by section (launching, results, logging, reading the state, decision points, applying actions).
4. `stages.py` (352): the three stages.
5. `budget.py` (91): the costs, below.

## Where the costs are

| Thing | File |
|---|---|
| Each model call and tool run is written to `runs/ledger.jsonl`, tagged with the campaign's run id | `ledger.py` |
| CPU time measured per process; GPU time from Ollama's compute time and the GPU solve's linear solver | `runner.py`, `llm.py`, `harnesses/gpu_harness.py` |
| A running launch's spend so far, reported to AuCaM every 2 s | `meter.py`, `exec_campaign._run_stage` |
| The price of a cloud call (token prices per model) | `llm.py`, `settings/llm_config.json` |
| Local tokens: electricity cost (`local_power` watts and $/kWh) against the API price of the same tokens; never limited | `local_cost.py`, `settings/llm_config.json`, shown by `live_view.py` |
| The limits of a campaign, what it has spent, whether there is room for one more call or launch | `budget.py` |
| The default limits (`settings/checks.json`, block `budget`) and the `--spending` option | `run_campaign.py` |
| The limits AuCaM enforces per stage | `settings/value_table.json`, block `limits` |
| What the cloud controller is told about the budget | `campaign_controller._budget()` |

## Where to change things

- **What a model is told:** `prompts/`, one file per model. `prompts/README.md` lists them.
- **Numbers, thresholds, modes, models:** `settings/`. `settings/README.md` lists what is where, including the rules that are code.
- **What the rules do after a failure:** `failure_rules.py`.
- **What the cloud controller sees and may do:** `controller_llm.py`.
- **The plain-language log lines:** `campaign_log.py`.
