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
| `harnesses/`, `prompts/`, `settings/` | Subprocess scripts, model prompts, numbers and rules |

File names below are unique, so the folder is left out.

## The flow

```
run_campaign.py        request ──► planner.py ──► criteria + N job specs ──► you approve
      │
session.py             runs rounds: after each one evolution.py reviews it, you see what it would send
      │                and planner.py writes the next round's designs
      │
aucam_run.py           one AuCaM campaign per round, with a workflow per stage launch and per model call (calls.py).
      │                What the machine has and what a stage takes of it is at the top of the file.
      │                books.py holds the ledger and the limits. The planner and the evolution agent
      │                between rounds are plain calls, booked in the same ledger
      │
controller/base.py     AuCaM polls it; it launches every design, reads each stage record as it
      │                finishes, queues the next stage and decides what follows a failure or a solve
      │                who decides is the mode, one file each in controller/ (static, rules, mixed, llm)
      │                  (controller_calls.py asks the model; prompts/controller.md is what it is told,
      │                   controller_llm.py what it reads and may do)
      │
launch.py              what one stage does, as a plain function:
                         design  builder.py      Builder writes CadQuery, design.py checks the shape
                         setup   setup.py        picks the faces; prepare.py meshes and writes the input deck
                         solve   solve.py        the solver (CPU, torch-fem) and the metrics
                       each stage writes one record (a StageRecord, core/schemas.py); the last one gives the result (schemas.py)
```

The output of a run is in `runs/campaigns/<timestamp>/` (see README, "What a run writes").

## Read in this order

1. `run_campaign.py`: the command, from request to printed report.
2. `aucam_run.py`: how a campaign is put together and run.
3. `controller/static_mode.py`, `rules_mode.py`, `mixed_mode.py` and `llm_mode.py`: what each mode does, with its settings at the top. Then the docstring at the top of `base.py`: what they share. The code under it is long; read it by section (launching, results, logging, reading the state, decision points, applying actions).
4. `launch.py`: the three stages.
5. `books.py`: the costs, below.

## Where the costs are

| Thing | File |
|---|---|
| What AuCaM charged, one row per stage, in `<run folder>/ledger.csv`, and its totals in `budget.json` | `books.py` |
| CPU and GPU hours: what a launch claims (`CLAIMS`) times its run time, worked out by AuCaM | `aucam_run.py` |
| Tokens and dollars of a model call, which only our code sees; its workflow reports them to AuCaM | `llm.py`, `meter.py` |
| Each model call of a campaign run as an AuCaM workflow | `calls.py`, `aucam_run.call_block` |
| The price of a cloud call (token prices per model) | `llm.py`, `settings/llm_config.json` |
| Local tokens: electricity cost (`local_power` watts and $/kWh); never limited | `settings/llm_config.json`, shown by `live_view.py` |
| Starting, answering and stopping a campaign from the browser | `live_view.py`, `live_control.py` |
| The limits of a campaign (enforced by AuCaM), what AuCaM says is spent, whether there is room for more | `books.py`, `aucam_run.build_spec` |
| The default limits (`campaign/books.py`, `DEFAULT_LIMITS`) and the `--spending` option | `run_campaign.py` |
| The limits AuCaM enforces per stage | `aucam_run.py`, `LIMITS` |
| What the cloud controller is told about the budget | `llm_mode._budget()` |

## Where to change things

- **What a model is told:** `prompts/`, one file per model. `prompts/README.md` lists them.
- **Numbers, thresholds, modes, models:** `settings/`. `settings/README.md` lists what is where, including the rules that are code.
- **What the rules do after a failure:** `rules_mode.py`.
- **What the cloud controller sees and may do:** `controller_llm.py`.
- **The plain-language log lines:** `campaign_log.py`.
