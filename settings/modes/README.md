# Controller modes

One file per mode. `--mode NAME` runs `modes/NAME.json`, and `--mode path/to/file.json` runs any file of the same shape. Every way the modes differ in behaviour is a key here. The code reads the keys (`mode_rules.py` loads and checks them) and never compares mode names.

What is **not** here:
- **Numbers** stay in `value_table.json`: caps (`rules.rerun_cap`, `controller.refine_cap`, `controller.fix_cap`, `controller.max_designs`), temperature steps (`rerun`), timeouts, bounds and the goal.
- **The cloud model's wording** is in `prompts/controller.md` and `prompts/scheduler.md`.

The mode files decide which of those numbers and prompts apply.

## The modes side by side

In one line each:
- **static**: launch only.
- **rules**: code reruns with a hint inside the caps.
- **mixed**: the cloud model decides inside the caps, while code starts the launches and handles GPU failures.
- **llm**: the cloud model has full control.

| Key | static | rules | mixed | llm |
|---|---|---|---|---|
| `cloud_controller` | false | false | true | true |
| `first_launch_settings` | table | table | table | llm |
| `after_failure` | stop | rules | llm | llm |
| `routine_failures_to_rules` | none | none | none | none |
| `after_solve` | keep | keep | llm | llm |
| `no_answer_on_failure` | stop | stop | rules | stop |
| `rerun_temperature_step` | none | after_any_rerun | none | none |
| `operator_messages` | false | false | true | true |
| `planner_variants` | false | false | true | true |
| `launch_scheduler` | gpu_memory | gpu_memory | gpu_memory | llm |
| `prompt` | standard | standard | standard | free |
| `caps` | true | true | true | false |
| `stop_repeats` | true | true | true | false |
| `rerun_from_solve` | false | false | false | true |
| `model_sets_solver_threads` | never | never | after_operator_message | always |
| `gpu_solve_handling` | code | code | code | llm |
| `cad_review` | table | table | table | llm |
| `round_end` | none | budget_share, failures | llm, failures | llm |
| `open_suggestions` | false | false | true | true |

The limits below apply in every mode, including llm:
- the spending budget
- the per-launch CPU/GPU-hour limits
- the setting `bounds`
- `controller.max_designs` and `controller.max_decisions`
- at most `capacity.gpus` design and setup launches at once
- `stop` only when you ask for it

## Who decides

| Key | Values | What it does | Where in the code |
|---|---|---|---|
| `cloud_controller` | true, false | Whether the cloud model is called at all. If true, the mode needs a spending budget: the campaign ends when `goal.feasible_designs` designs meet every limit, compute runs out, or the model has nothing more to try. If false, it ends when every design has finished. Idle-slot decisions are on whenever this is true. | `campaign_controller.decide`, `is_goal_reached`, `_idle_check`; `budget.limits_from_option` |
| `first_launch_settings` | `table`, `llm` | `llm`: one model call before anything launches sets the design, setup and solve settings, within `bounds`. `table`: the value table's `settings`. | `campaign_controller._begin`, `_resolve_start` |
| `after_failure` | `stop`, `rules`, `llm` | What follows a failed stage. `stop`: the design ends. `rules`: `failure_rules.rules_action` reruns with a hint or stops. `llm`: the model decides, except for the failures listed in `routine_failures_to_rules`. | `campaign_controller._failure`, `decide_action`, `_llm_failure` |
| `routine_failures_to_rules` | list of `"stage:reason"` | Failures that go to the rules before the model (`*` matches anything). A pattern counts only on a design's first failure, unless it starts with `*:`. Empty in every mode now; the old mixed list was `["design:*", "setup:invalid_choice", "*:llm_error", "*:timeout"]` (the value table's `controller.mixed_routine`). | `campaign_controller._routine` |
| `after_solve` | `keep`, `llm`, `llm_if_flagged` | What follows a successful solve. `llm_if_flagged`: the model is asked only when the solve misses a limit, has warnings, is unscored or is on the best front; otherwise it is kept. | `campaign_controller._solve_succeeded`, `_solved` |
| `no_answer_on_failure` | `stop`, `rules` | When the model gives no usable answer on a failure (timeout, error, invalid reply). `stop`: the design ends with its failure. `rules`: `rules_action` decides. A solve is kept either way. | `campaign_controller._fallback` |
| `rerun_temperature_step` | `none`, `rule_reruns`, `after_any_rerun` | Raise the design or setup temperature by `value_table.json` `rerun.*_temperature_step` per rerun. `rule_reruns`: only on reruns the rules ordered (routine failures, or a fallback). `after_any_rerun`: on every design and setup launch of a design that has been rerun. | `campaign_controller._settings_for`, `_rerun` |
| `operator_messages` | true, false | Lines typed in the terminal go to the model at once. | `exec_campaign.run_campaign`, `run_campaign.main` |
| `planner_variants` | true, false | A `fresh` launch_variant asks the planner for a new design idea. If false, it copies the first job. | `run_campaign.main` |

## Who runs the machine, and which limits apply

| Key | Values | What it does | Where in the code |
|---|---|---|---|
| `launch_scheduler` | `gpu_memory`, `llm` | Who decides which queued launch starts. `gpu_memory`: first in, first out, with a solve started only when the GPU has memory for it, up to `parallel.solve` (`gpu_policy.GpuUsagePolicy`). `llm`: a separate model call picks the launches and may send a solve to the CPU (`gpu_policy.LLMStartPolicy`, prompt `SCHEDULE_PROMPT`); `parallel` is lifted to 16 per stage as a runaway guard. `capacity.gpus` still limits design and setup either way. | `exec_campaign.build_spec` |
| `prompt` | `standard`, `free` | Which controller system prompt is used: `controller_prompts.system_prompt(free)`. It also picks the matching resources block of the snapshot. Must be `free` exactly when `launch_scheduler` is `llm`. | `controller_calls._worker`, `campaign_controller._resources` |
| `caps` | true, false | The value table's rerun, refine and fix caps, and the rule that a new variant needs a free GPU slot. | `controller_llm._reasons`, `_missing_parent` (via `view["caps"]`) |
| `stop_repeats` | true, false | Stop a design whose rerun made the same script or the same face choice again; refuse an identical launch; refuse a refine at a node limit that already failed. | `campaign_controller._design_succeeded`, `_setup_succeeded`, `_repeats_launch`, `_apply_refine` |
| `rerun_from_solve` | true, false | Lets the model rerun a failed design from the solve (the same design and faces). | `controller_llm._reasons` |
| `model_sets_solver_threads` | `never`, `after_operator_message`, `always` | Whether a `solver_threads` value from the model is used at decisions. The first-launch call never sets it, in any mode. | `campaign_controller._apply`, `_resolve_start` |
| `gpu_solve_handling` | `code`, `llm` | `code`: a GPU solve waits for memory, an out-of-memory error is retried once alone, and a failure falls back to CalculiX. `llm`: the solve starts at once, and a failure goes to the model. | `exec_campaign._llm_control_env` sets `MECH_LLM_LLM_CONTROL`, read by `gpu_solver.llm_control()` and `sim_job` |
| `cad_review` | `table`, `llm` | Who sets the run setting `cad_review_rounds`: after a valid design, a cloud model looks at pictures of it and a code check measures it, and the Builder rebuilds it when it is flagged, at most that many times (0: off). `table`: the value table's `settings.cad_review_rounds` (1) applies to every design launch, a fixed rule; the model is not offered it. `llm`: the model sets it per launch inside `bounds` (0 to 2) and the table's number is only the starting value. There is no command-line option: the mode decides, and the number is in the table (0 there turns it off). `llm` needs `cloud_controller` true and `prompt` free. | `stages._make_design`, `cad_review.review_design`; `campaign_controller.__init__` (bounds), `controller_prompts.READ_CAD_REVIEW` |

## Rounds

A session (`session.py`) runs a request as up to `rounds.max_rounds` rounds, one campaign each. Between rounds the evolution agent (`evolution.py`, role `evolution`, the planner's model) reviews the designs and writes feedback for the planner. It may propose a change to the locked criteria, which you approve or reject.

| Key | Values | What it does | Where in the code |
|---|---|---|---|
| `round_end` | list of `"failures"`, `"llm"`, `"budget_share"` | What may end a round early. Empty: one campaign, no rounds. `failures`: `value_table.json` `rounds.failure_limit` designs finished without a simulation or miss a limit. `llm`: the model's `end_round` action (needs `cloud_controller`). `budget_share`: a round gets what is left of `--spending` divided by the rounds left, and the next round follows when it is used; without it a round may use everything left. A round also ends when nothing is left to do (every design finished, or the model has nothing more to try). | `campaign_controller._round_check`, `_may_end_round`; `session.round_share`, `next_step` |

| Key | Values | What it does | Where in the code |
|---|---|---|---|
| `open_suggestions` | true, false | New materials and changes to default values may be proposed. A material that is not listed may be named in the request (the planner gives its properties) or proposed between rounds. Between rounds the evolution agent may propose a new value for any value table entry, the budget or the number of designs, from the results or from what you typed. Nothing applies without your yes. An approved default holds for that session only; an approved material is saved in `custom_materials.json`. | `planner.understand`, `evolution.review`, `defaults.py`, `session.py` |

With `budget_share` or not, `rounds.cloud_reserve_usd` is held back for the calls between rounds while another round remains. `--rounds 1` turns rounds off in any mode.

`llm` mode has no failure limit: if the model never ends the round, the first round can use the whole budget.

## Checks when a mode loads

`mode_rules.load_mode` refuses a file with a missing or unknown key, a value outside the lists above, or a combination the code cannot run. For example:
- `after_failure` set to `llm` without `cloud_controller`
- `launch_scheduler: llm` with `prompt: standard`
- a model-only key such as `operator_messages: true` in a mode without the cloud model
