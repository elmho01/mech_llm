# Settings and rules

Edit a value and run again. Keys starting with `_` are notes.

| To change | File |
|---|---|
| Settings of a mode: temperatures, timeouts, fidelity, goal, rounds, rerun cap, failure limit | the top of its file in `controller/`; what every mode shares is at the top of the class in `controller/base.py` |
| What the controller model may set, its caps and time limits | the top of `controller/llm_mode.py` |
| Launches at once, CPU threads, what a stage claims, spending limit per launch | the top of `campaign/aucam_run.py` |
| Controller reply lengths, scheduler interval, default spending | the top of `controller/controller_prompts.py`, `controller/llm_mode.py`, `campaign/books.py` |
| Face-choice doubts, envelope tolerance, setup check ranges, reply lengths of an agent | the top of its file in `agents/` |
| Mesh levels, stress exclusion radius, load patch | the top of `stages/prepare.py` |
| Memory the solves running at once may take | the top of `stages/solve.py` |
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
