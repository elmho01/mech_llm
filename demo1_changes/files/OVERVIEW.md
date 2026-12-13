# How mech_llm fits together

One command runs a whole campaign: `python run_campaign.py "request"`. This page is the map; README.md has setup, options and output files.

## The flow

```
run_campaign.py        request ──► planner.py ──► criteria + N job specs ──► you approve
      │
exec_campaign.py       builds the AuCaM campaign: one workflow per stage (design, setup, solve),
      │                the caps from value_table.json, the cost limits from budget.py
      │
campaign_controller.py AuCaM polls it; it launches every design, reads each stage record as it
      │                finishes, queues the next stage and decides what follows a failure or a solve
      │                  static: none   rules: value table rules   llm / mixed: the cloud model
      │                  (controller_calls.py asks the model; controller_prompts.py is what it is told,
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
3. The docstring at the top of `campaign_controller.py`: the modes and what the controller may do. The code under it is long; read it by section (launching, results, logging, reading the state, decision points, applying actions).
4. `stages.py` (352): the three stages.
5. `budget.py` (91): the costs, below.

## Where the costs are

| Thing | File |
|---|---|
| Each model call and tool run is written to `runs/ledger.jsonl`, tagged with the campaign's run id | `ledger.py` |
| The price of a cloud call (token prices per model) | `llm.py`, `llm_config.json` |
| The limits of a campaign, what it has spent, whether there is room for one more call or launch | `budget.py` |
| The default limits (`DEFAULT_LIMITS`) and the `--spending` option | `budget.py`, `run_campaign.py` |
| The limits AuCaM enforces per stage | `value_table.json`, block `limits` |
| What the cloud controller is told about the budget | `campaign_controller._budget()` |

## Where to change things

| To change | Look in |
|---|---|
| Numbers: parallel runs, settings, rerun rules, bounds, goal | `value_table.json` (loaded by `value_table.py`) |
| Default cost limits | `budget.py` |
| What the cloud controller is told (its prompts, the hint texts) | `controller_prompts.py` |
| What the cloud controller sees and may do (snapshot, actions, checks) | `controller_llm.py` |
| The rules after a failure (rules mode) | `value_table.json` block `rules`, `campaign_controller.rules_action` |
| How a design's CAD is written and repaired | `builder_llm.py`, `repair_loop.py`, `cad_tool.py` |
| How faces are picked | `setup_agent.py` |
| How designs are scored and ranked | `scoring.py`, `scoring_config.json` |
| Which model does which job | `llm_config.json` |
| The plain-language log lines | `campaign_log.py` |
