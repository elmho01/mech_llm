# Prompts

One file per model. Edit the text under a `=== name ===` line; the change applies from the next run.

| File | Model | What it decides |
|---|---|---|
| `intake.md` | cloud | your request -> criteria |
| `planner.md` | cloud | criteria -> designs |
| `builder.md` | local | the CadQuery script, and every redo of it |
| `setup.md` | local; cloud for the checks (llm) | which faces are held and loaded; with `setup_prepares`, whether that and the mesh are right |
| `cad_check.md` | cloud | does the pictured part look right |
| `controller.md` | cloud | what to retry, refine or drop (mixed, llm) |
| `scheduler.md` | cloud | which waiting launches start (llm) |
| `evolution.md` | cloud | what the next round changes |

Which model each one uses is in `settings/llm_config.json`.

- Notes above the first `===` line are never sent.
- Do not rename or delete a section: the run stops at start-up and names the missing one.
- `{words}` in braces are filled in by code.
- The text a model is given about one particular design (requirements, face table, results) is assembled in code:
  `schemas.JobSpec.builder_prompt`, `setup_agent.user_prompt`, `planner.py`, `evolution.review`,
  `cad_check.brief_text`, `controller_llm.build_snapshot`.
