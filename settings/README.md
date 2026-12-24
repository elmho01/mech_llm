# Settings and rules

Edit a value and run again. Keys starting with `_` are notes.

| To change | File |
|---|---|
| Run settings (temperature, fidelity, timeouts, CAD review rounds), parallel runs, per-stage limits | `value_table.json`: `settings`, `parallel`, `claims`, `limits` |
| Rerun cap, round limit, failure limit, goal, controller caps | `value_table.json`: `rules`, `rounds`, `goal`, `controller` |
| What the controller may set, and in what range | `value_table.json`: `bounds` |
| Controller reply lengths, scheduler interval, default spending | the top of `controller/controller_prompts.py`, `controller/start_policy.py`, `campaign/budget.py` |
| Face-choice doubts, envelope tolerance, setup check ranges, reply lengths of an agent | the top of its file in `agents/` |
| Mesh levels, stress exclusion radius, load patch | the top of `stages/prepare.py` |
| Who decides what in each mode | `modes.csv` (rules explained in `modes.md`) |
| Materials | `materials.csv` |
| Which model does which job, token prices | `llm_config.json` |

Rules that are logic rather than numbers live in code:

| Rule | Where |
|---|---|
| What happens after a failure (rules mode, routine failures in mixed) | `controller/rules_mode.py` |
| Code check on a face choice, and what makes it doubtful | `setup.check_choice`, `find_doubts` |
| Which simulation failures a new face choice could cure | `setup.fixable_by_setup` |
| What the controller's actions are allowed to do | `controller_llm.py` |
| Ranking and feasibility | `scoring.py` |

The wording each model is given is in `../prompts/`.
