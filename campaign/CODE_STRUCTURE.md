# mech_llm code structure

How the pipeline is put together after the move to AuCaM (every round is its own AuCaM campaign). Where a file
has a longer explanation, it is at the top of that file; this page says which file to open.

## The idea in one picture

```
run_campaign.py  ──►  session.run_session            the rounds of one request (campaign/session.py)
                          │  for each round k:
                          │    round_share()          the round's limits: what is left of --spending
                          │    campaign.run_round()   ONE AuCaM campaign (campaign/live_campaign.py)
                          │       ├─ StageController          decides what to launch and what follows each stage
                          │       ├─ scheduling policy        AuCaM's FIFO, or LLMStartPolicy in mode llm
                          │       └─ workflows (AuCaM runs them)
                          │            design / setup / solve        one stage attempt each
                          │            local_call / cloud_call       one model call each
                          │    evolution.review()  ┐  plain model calls between rounds: counted by a meter,
                          │    planner.plan()      ┘  booked in the ledger (LiveCampaign.model_calls)
                          ▼
                      Session (session.json, ledger.csv)
```

AuCaM does: start workflows when what they claim is free, charge them (claimed cores/GPUs × run time, plus what
they report), enforce each launch's limit and the round's limits, send CANCEL, cancel a silent
workflow (`stale_timeout_s`), end the campaign when the limit is spent.

The code here does only what AuCaM has no object for: choosing what to launch (the controller), the model calls'
waiting threads (the broker), the stage functions, and the books (the ledger).

## Files, by folder

### campaign/ — a session and its AuCaM campaigns
| File | What it holds |
|---|---|
| `session.py` | `run_session`: the rounds, the questions between rounds (evolution agent, plan, approvals), `Keyboard` (the one reader of what you type), the budget helpers (`round_share`, `budget_used_up`, `next_step`). |
| `live_campaign.py` | `LiveCampaign`: `run_round` builds a round's controller, policy and spec and runs the campaign; `model_calls` is the plain-call context for between rounds; `spent()` reads the ledger. |
| `exec_campaign.py` | The workflows: `_run_stage`, `_run_call`, the shared `_watch` loop (the heartbeat); `build_spec` (the `CampaignSpec`); `register_round`; `CampaignRun`. |
| `flow_bridge.py` | `FlowBridge.run`: a stage's subprocess as an AsyncFlow task of its workflow, so cancelling the stage kills the process tree. |
| `calls.py` | Model calls inside a round: `Broker` (the waiting threads), `Request` (what a call workflow runs), `through` / `run_in` (route a thread's calls through the broker). |
| `ledger.py` | The books: `Ledger.file` (an AuCaM result), `Ledger.book` (plain calls), `spending(rows)`; `ledger.csv`, `budget.json`. |
| `budget.py` | `Budget`: a round's limits, what AuCaM charged it, `has_room()`. |

### controller/ — what to launch and what follows
| File | What it holds |
|---|---|
| `campaign_controller.py` | `ModelController`: mixed and llm, where the cloud model decides (`_cancel_discarded`, the calls, the actions). |
| `base.py` | `StageController`: what every mode shares, the round's AuCaM controller. `decide` (every poll), `on_complete` (a finished stage → next step), `cancel_reason`, the per-design failure count (`_failure_limit_hit`), `_end` and its reasons. |
| `start_policy.py` | `LLMStartPolicy`: in mode `llm` the model picks which waiting launch starts (AuCaM's `refresh` / `select`). Other modes use AuCaM's own `FIFOSchedulingPolicy`. |
| `mode_rules.py` | `ModeRules`: one column of `settings/modes.csv` (who decides what). |
| `controller_llm.py`, `controller_prompts.py`, `controller_calls.py` | The cloud controller: snapshots, reply schemas, prompts, the calls. |
| `static_mode.py`, `rules_mode.py` | What those modes do after a failure and after a solve. `rules_action` is also used by mixed. |
| `campaign_log.py` | The plain-language lines (`decisions.txt`, `events.txt`). |

### stages/ — one stage attempt
`launch.py` (`design_stage`, `setup_stage`, `solve_stage`) and each stage's helpers: `design.py` (run and check the CAD
script), `prepare.py` (faces, mesh, input deck), `solve.py` (the solver subprocess and the metrics), `pictures.py`.
Setup meshes and writes the deck in every mode; solve only solves. A finer re-solve is another mesh in setup.
The programs in `harnesses/` do the heavy computing, each in its own process.

### core/ — shared
`llm.py` (the one client), `meter.py` (counts a call's or stage's use), `processes.py` (subprocesses, and the stop
switch), `loading.py` (prompts and materials), `schemas.py` (every record, `RunSettings` and `StageRecord` included),
`scoring.py` (limits and ranking),
`value_table.py` (loads `settings/value_table.json`), `runlog.py`.

### Others
`agents/` the model agents (planner, setup, CAD review, evolution) · `ui/live_view.py` the live page ·
`prompts/` · `settings/`.

## The life of a round

1. `run_session` computes the round's limits (`round_share`) and calls `LiveCampaign.run_round`.
2. `run_round` makes the mode's controller for the jobs, registers it (`exec_campaign.register_round`), builds the
   `CampaignSpec` (`build_spec`) and runs `CampaignManager.run` on this thread.
3. Every poll AuCaM calls `StageController.decide`: it hands back launch requests (the first design stages, the
   queued reruns, the model calls waiting in the broker) and decisions (CANCEL for a design the model cancelled).
4. AuCaM starts a launch when what it claims is free (design and setup: 1 CPU and 1 GPU, a setup that only meshes
   again no GPU; solve: its threads) and
   runs the workflow block (`design_block` …) → `_run_stage`, which runs the stage function on a thread and
   `_watch`es it.
5. A stage function makes its model calls through the broker: each is a `local_call` / `cloud_call` workflow
   (`_run_call`). A call a stage asked for claims no GPU of its own (the stage holds it).
6. When a workflow ends, AuCaM calls `on_complete`: the result is filed in the ledger (`Ledger.file`), the stage
   record is read, and `_advance` decides the next launch, or ends the design.
7. The campaign ends when every design is finished, the goal is met, the round's budget is spent, the model ends the
   round, or you stop. Stages still running are stopped at once (`StageController._end`).
8. `_result` fills the `CampaignRun` from the ledger and the controller; `run_session` goes on to the next round.

## Where a setting lives

| Setting | File |
|---|---|
| Who decides what, per mode | `settings/modes.csv` (explained in `settings/modes.md`) |
| Claims, parallel, limits per stage; rounds; failure limit | `settings/value_table.json` |
| Limits on a controller reply; scheduler interval; default spending | the top of `controller_prompts.py`, `start_policy.py`, `budget.py` |
| Thresholds and limits of an agent | the top of its file in `agents/` |
| Spending limits | `--spending` of `run_campaign.py` |

Every round reads these again when it starts, so a change you approve between rounds holds from the next round.

## What is custom, and why

| Custom code | Why AuCaM does not do it |
|---|---|
| `StageController` (what follows a stage) | The decision logic is the project. AuCaM's controller is the place it plugs in. |
| `Broker` and `calls.py` | A stage's own thread waits for a model call. AuCaM has no "call from inside a workflow". |
| Stage functions and `launch.py` | The work itself. |
| `FlowBridge` | The stage code is plain threads; the bridge hands each subprocess to AsyncFlow, so AuCaM's cancel works on it. |
| `LLMStartPolicy` | The scheduling by a model; AuCaM's policy is the hook. |
| `Ledger` | AuCaM reports per workflow; the ledger puts a stage and its model calls on one row, and holds the plain calls. |
| `session.py` | The rounds, the user's questions between them and the evolution agent. |
| Plain calls between rounds | A call made while the user thinks must not hold a campaign open. Its cost is booked in the ledger and taken off the next round's budget. |

## Not done yet

- Chaining a round's stages with AuCaM's `WorkflowDependency`.
- Steering modes as AuCaM objects.
