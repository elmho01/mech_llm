# Controller modes

`modes.csv` has one row per rule and one column per mode (`static`, `rules`, `mixed`, `llm`). `--mode NAME` runs that column. Every way the modes differ in behaviour is a row. `mode_rules.read_table` reads the table, `mode_rules.load_mode` turns one column into the settings the code uses and checks them, and the code never compares mode names.

Editing: change a cell and run again. `true`/`false` may be in capitals. Separate the items of a list with `;` and write `none` for an empty one. To add a mode, add a column with a value in every row. Rows starting with `_` and the `what_it_does` column are not read.

What is **not** here:
- **Numbers** stay in `value_table.json`: caps (`rules.rerun_cap`, `controller.refine_cap`, `controller.fix_cap`, `controller.max_designs`), temperature steps (`rerun`), timeouts, bounds and the goal.
- **The cloud model's wording** is in `prompts/controller.md` and `prompts/scheduler.md`.

The mode decides which of those numbers and prompts apply.

## Limits in every mode

The limits below apply in every mode, including llm:
- the spending budget
- the per-launch CPU/GPU-hour limits
- the setting `bounds`
- `controller.max_designs` and `controller.max_decisions`
- at most `capacity.gpus` design and setup launches at once
- `stop` only when you ask for it

## Who decides

| Rule | Values | What it does | Where in the code |
|---|---|---|---|
| `cloud_controller` | true, false | Whether the cloud model controls the campaign. false does not mean no cloud calls: the planner, the CAD picture review (`cad_review` table) and the evolution agent between rounds still use it. If true, the mode needs a spending budget: the campaign ends when `goal.feasible_designs` designs meet every limit, compute runs out, or the model has nothing more to try. If false, a single campaign ends when every design has finished; a session's round also ends once enough of its designs meet every limit to reach the goal, counting earlier rounds. Idle-slot decisions are on whenever this is true. | `campaign_controller.decide`, `is_goal_reached`, `_idle_check`; `budget.limits_from_option` |
| `first_launch_settings` | `table`, `llm` | `llm`: one model call before anything launches sets the design, setup and solve settings, within `bounds`. `table`: the value table's `settings`. | `campaign_controller._begin`, `_resolve_start` |
| `after_failure` | `stop`, `rules`, `llm` | What follows a failed stage. `stop`: the design ends. `rules`: `failure_rules.rules_action` reruns with a hint or stops. `llm`: the model decides, except for the failures listed in `routine_failures_to_rules`. | `campaign_controller._failure`, `decide_action`, `_llm_failure` |
| `routine_failures_to_rules` | list of `"stage:reason"` | Failures that go to the rules before the model (`*` matches anything). A pattern counts once per process of a design (CAD creation, face selection, simulation): the rules fix that process once, and its next failure goes to the model. It also goes to the model when the design has used its `rules.rerun_cap` retries, which the rules' and the model's reruns share. A pattern that starts with `*:` always counts. Mixed: `design:*; setup:invalid_choice`. | `campaign_controller._routine` |
| `after_solve` | `keep`, `llm`, `llm_if_flagged` | What follows a successful solve. `llm_if_flagged`: the model is asked only when the solve misses a limit, has warnings, is unscored or is on the best front; otherwise it is kept. | `campaign_controller._solve_succeeded`, `_solved` |
| `refine_near_limit` | `off`, `code`, `llm` | A solve whose deflection or safety factor is within value_table.json `rules.refine_margin` (0.10: 10%) of its limit, on either side (passing or failing), is solved again one level finer (`coarse`, `medium`, `fine`) on the same design and faces. A result that misses the mass limit, or misses deflection or safety factor by more than the margin, is not solved again, and the controller model may not ask for it either: it fails anyway. `code`: code queues it (not counted against `refine_cap`). `llm`: the model is told to refine it, and the state lists it as `needs_finer_solve`; needs `cloud_controller` true. Until it is confirmed it does not count toward the goal. A result at `fine`, or whose finer solve failed, counts as it is (the failed case with a warning). `off`: nothing. | `campaign_controller._near`, `_solve_finer`; `controller_llm.goal_count`, `near_limits`; `evolution.meets` |
| `no_answer_on_failure` | `stop`, `rules` | When the model gives no usable answer on a failure (timeout, error, invalid reply). `stop`: the design ends with its failure. `rules`: `rules_action` decides. A solve is kept either way. | `campaign_controller._fallback` |
| `rerun_temperature_step` | `none`, `rule_reruns`, `after_any_rerun` | Raise the design or setup temperature by `value_table.json` `rerun.*_temperature_step` per rerun. `rule_reruns`: only on reruns the rules ordered (routine failures, or a fallback). `after_any_rerun`: on every design and setup launch of a design that has been rerun. | `campaign_controller._settings_for`, `_rerun` |
| `operator_messages` | true, false | Lines typed in the terminal go to the model at once. | `exec_campaign.run_campaign`, `run_campaign.main` |
| `planner_variants` | true, false | A `fresh` launch_variant asks the planner for a new design idea. If false, it copies the first job. | `run_campaign.main` |

## Who runs the machine, and which limits apply

| Rule | Values | What it does | Where in the code |
|---|---|---|---|
| `launch_scheduler` | `fifo`, `llm` | Who decides which queued launch starts. `fifo`: AuCaM's own first-in-first-out policy, up to `parallel.<stage>` of a stage at once. `llm`: a separate model call picks the launches (`start_policy.LLMStartPolicy`, prompt `SCHEDULE_PROMPT`); `parallel` is lifted to 16 per stage as a runaway guard. `capacity.gpus` limits design and setup either way. | `exec_campaign.build_spec` |
| `prompt` | `standard`, `free` | Which controller system prompt is used: `controller_prompts.system_prompt(free)`. It also picks the matching resources block of the snapshot. Must be `free` exactly when `launch_scheduler` is `llm`. | `controller_calls._worker`, `campaign_controller._resources` |
| `caps` | true, false | The value table's rerun, refine and fix caps, and the rule that a new variant needs a free GPU slot. | `controller_llm._reasons`, `_missing_parent` (via `view["caps"]`) |
| `stop_repeats` | true, false | Stop a design whose rerun made the same script or the same face choice again; refuse an identical launch; refuse a refine at a node limit that already failed. | `campaign_controller._design_succeeded`, `_setup_succeeded`, `_repeats_launch`, `_apply_refine` |
| `rerun_from_solve` | true, false | Lets the model rerun a failed design from the solve (the same design and faces). | `controller_llm._reasons` |
| `setup_prepares` | true, false | Where the simulation is set up. false: setup only picks the faces, and solve meshes at a `fidelity` level, writes the input deck and solves. true (llm): setup picks the faces (local model), a cloud model (`setup_check` in `llm_config.json`) checks them and picks the mesh and the stress-exclusion radius inside the ranges of `checks.json` `setup_check`, code meshes and writes the input deck, and the model checks that; solve only solves. There are no fidelity levels: a re-solve is another mesh made in setup, a result near a limit is confirmed when two meshes agree on every limit and the finer has 1.5 times the nodes, and the radius first used for a design's faces is kept. `value_table.json` `setup_prepares` gives setup two answers and longer launches. Needs `cloud_controller` true and `refine_near_limit` `off` or `llm`. | `launch._prepare_setup`, `setup_agent.run_checked_setup`, `sim_job.solve_prepared`, `campaign_controller._apply_refine` |
| `model_sets_solver_threads` | `never`, `after_operator_message`, `always` | Whether a `solver_threads` value from the model is used at decisions. With `always` the first-launch call may set it too. All CPU work of a campaign shares value_table.json `capacity.cpus` (16) threads. | `campaign_controller._apply`, `_resolve_start` |
| `cad_review` | `table`, `llm`, `off` | Who sets the run setting `cad_review_rounds`: after a valid design, a cloud model looks at pictures of it and a code check measures it, and the Builder rebuilds it when it is flagged, at most that many times (0: off). `table`: the value table's `settings.cad_review_rounds` applies to every design launch, a fixed rule; the model is not offered it. `llm`: the model sets it per launch inside `bounds` (0 to 3) and the table's number is only the starting value. The mode decides who sets it. The number is the table's, and `run_campaign.py --cad-review N` replaces it for one run (0 turns the review off; no effect where the mode's value is `off`). `off`: never looks at the pictures and never rebuilds from them (`static`, which therefore differs from the other modes by more than its controller). In every mode, review or not, code measures a new design against the envelope and keep-out boxes, and one that does not fit is failed (`out_of_bounds`) and not set up or simulated (checks.json `fit`). `llm` needs `cloud_controller` true. With `first_launch_settings` `table`, a design's first launch still uses the table's number, and the model's choice applies to reruns and variants. | `stages._make_design`, `cad_review.review_design`; `campaign_controller.__init__` (bounds), `controller_prompts.READ_CAD_REVIEW` |

## Rounds

A session (`session.py`) runs a request as up to `rounds.max_rounds` rounds, one campaign each. Between rounds the evolution agent (`evolution.py`, role `evolution`, the planner's model) reviews the designs and writes feedback for the planner. It may propose a change to the locked criteria, which you approve or reject.

| Rule | Values | What it does | Where in the code |
|---|---|---|---|
| `round_end` | list of `"llm"`, `"budget_share"` | What may end a round early. Empty: one campaign, no rounds. (A design with `value_table.json` `rounds.design_failure_limit` failure events is stopped on its own; failures never end a round.) `llm`: the model's `end_round` action (needs `cloud_controller`). The model is shown how the round is going (designs finished, failed or missed, failed launches) and the last round's feedback; where it has `llm`, `value_table.json` `rounds.round_check_every` also asks it outright after that many failed or missed designs (0: never; `run_campaign.py --round-check N` sets it for one run). `budget_share`: a round gets what is left of `--spending` divided by the rounds left, and the next round follows when it is used; without it a round may use everything left. A round also ends when nothing is left to do (every design finished, or the model has nothing more to try). | `campaign_controller._round_check`, `_may_end_round`; `session.round_share`, `next_step` |

| Rule | Values | What it does | Where in the code |
|---|---|---|---|
| `open_suggestions` | true, false | New materials and changes to default values may be proposed. A material that is not listed may be named in the request (the planner gives its properties) or proposed between rounds. Between rounds the evolution agent may propose a new value for any value table entry, the budget or the number of designs, from the results or from what you typed. Nothing applies without your yes. An approved default holds for that session only; an approved material is saved in `custom_materials.json`. | `planner.understand`, `evolution.review`, `defaults.py`, `session.py` |
| `free_questions` | true, false | With `--active`, what the intake model may ask. false: up to 4 questions, each about a value the request left out (not keep-out boxes or fixed directions). true: the model asks up to 4 questions about anything (the part's use, how it is mounted or made, how many, its look), one at a time: it reads each reply before it writes the next question or stops. Each question has the criterion it is about, or none. true needs `cloud_controller` true. `--active` asks in every mode, whatever this is set to, and in every mode the replies update the criteria and are added to the request text the planner (every round and variant), the evolution agent and the picture reviewer read, so what no criterion holds still reaches the designs. | `planner._ask_one_by_one`, `_next_question`, `with_answers`, `prepare` |

With `budget_share` or not, `rounds.cloud_reserve_usd` is held back for the calls between rounds while another round remains. `--rounds 1` turns rounds off in any mode.

`llm` mode has no failure limit: if the model never ends the round, the first round can use the whole budget.

## Checks when a mode loads

`mode_rules.load_mode` refuses a column with a missing or unknown rule, a value outside the lists above, or a combination the code cannot run. For example:
- `after_failure` set to `llm` without `cloud_controller`
- `launch_scheduler: llm` with `prompt: standard`
- a model-only rule such as `operator_messages: true` in a mode without the cloud model
