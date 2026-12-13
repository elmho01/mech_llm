demo1: cleanup and modularising of mech_llm

demo1_cleanup.patch   the first patch (cleanup, budget.py, value_table.py, controller_calls.py, OVERVIEW.md). Already applied.
demo1_prompts.patch   second patch: the controller's prompts moved to controller_prompts.py (apply next)
files/                the final version of each new or changed file, if you would rather copy than patch

Apply the second patch, from the repo root on branch demo1:

  git apply --check demo1_changes/demo1_prompts.patch
  git apply demo1_changes/demo1_prompts.patch
  git status                  # controller_prompts.py is untracked until you git add it

Start reading at OVERVIEW.md. Nothing in this folder has been run.
