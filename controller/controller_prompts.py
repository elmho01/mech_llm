"""Everything the controller's cloud model is told. The wording is in prompts/controller.md and
prompts/scheduler.md (what the Builder is told on a controller's behalf: prompts/builder.md); this file only loads
it and joins it.

  system_prompt(free)   the system prompt of every controller decision (the first launch, a failure, a solve, an idle
                        resource, an operator message). free=True when the mode says prompt "free" (--mode
                        llm), where the model also starts the launches.
  SCHEDULE_PROMPT       the system prompt of the separate scheduling call (launch_scheduler "llm" only)
  START_REPLY_HINT      the reply instruction inside the first-launch snapshot
  CONTROLLER_NOTE, SEED_*, VARIANT_*   the texts of a hint that a launched design receives
"""
import json
import pathlib

from core import checks
from core import prompt_files

_LIMITS = checks.load("controller")
_TABLE = json.loads((pathlib.Path(__file__).parent.parent / "settings" / "value_table.json").read_text())
_NUMBERS = {"max_actions": _LIMITS["max_actions"], "max_why": _LIMITS["max_why_chars"],
            "max_advice": _LIMITS["max_advice_chars"], "max_message": _LIMITS["max_message_chars"],
            "fix_cap": _TABLE["controller"]["fix_cap"],
            "refine_margin_pct": round(100 * _TABLE["rules"].get("refine_margin", 0.10)),
            "cad_review_rounds": _TABLE["settings"]["cad_review_rounds"]}


def _c(name):
    return prompt_files.fill(prompt_files.get("controller", name), **_NUMBERS)


def _s(name):
    return prompt_files.fill(prompt_files.get("scheduler", name), **_NUMBERS)


def _b(name):
    return prompt_files.get("builder", name)


# ---------------- the system prompt: who the model is ----------------
ROLE = _c("role")

# ---------------- the system prompt: how the campaign runs ----------------
HEAD_RUNS = _c("head_runs")
RUN_LAUNCHES = _c("run_launches")
RUN_GPU = _c("run_gpu")
# the free prompt (prompt "free" in settings/modes.csv): the model also starts the launches, so the scheduling
# rules are told to it differently
RUN_GPU_FREE = _c("run_gpu_free")
RUN_GOAL = _c("run_goal")
RUN_DECISION_POINTS = _c("run_decision_points")
RUN_RANKING = _c("run_ranking")

# ---------------- the system prompt: operator messages ----------------
OPERATOR_MESSAGES = _c("operator_messages")

# ---------------- the system prompt: the reply and the actions ----------------
REPLY_FORMAT = _c("reply_format")
ACTION_KEEP = _c("action_keep")
# {from_stages} is filled in by system_prompt(): FROM_STAGES, or FROM_STAGES_FREE in the free prompt
ACTION_RERUN = _c("action_rerun")
FROM_STAGES = _c("from_stages")
FROM_STAGES_FREE = _c("from_stages_free")
ACTION_REFINE = _c("action_refine")
ACTION_VARIANT = _c("action_variant")
ACTION_CANCEL = _c("action_cancel")
ACTION_STOP = _c("action_stop")

# only in a mode whose round_end has "llm", while rounds are on
ACTION_END_ROUND = _c("action_end_round")

# ---------------- the system prompt: rules for the actions ----------------
# Rule 1 is two sentences: the slot sentence is left out in the free prompt (the model sees the GPU itself)
VARIANT_SLOT_RULE = _c("variant_slot_rule")
VARIANT_PARENT_RULE = _c("variant_parent_rule")
# Rule 2: prefer a fix to a fresh variant (the caps differ in the free prompt)
PREFER_FIX_RULE = _c("prefer_fix_rule")
PREFER_FIX_RULE_FREE = _c("prefer_fix_rule_free")
FAILED_RESOLVE_RULE = _c("failed_resolve_rule")
REFINE_NEAR_LIMIT_RULE = _c("refine_near_limit_rule")
OPTIONAL_SETTINGS = _c("optional_settings")

# ---------------- the system prompt: reading the state ----------------
HEAD_READING = _c("head_reading")
READ_SUCCESS = _c("read_success")
READ_FACES = _c("read_faces")
READ_RERUN = _c("read_rerun")
READ_REPEAT_STOPPED = _c("read_repeat_stopped")
# (READ_REPEAT_STOPPED is left out in the free prompt)
READ_ENVELOPE = _c("read_envelope")
READ_SPEND = _c("read_spend")
READ_ESTIMATES = _c("read_estimates")

READ_CAD_REVIEW = _c("read_cad_review")
# sent with ACTION_END_ROUND: what "round" in the state holds
READ_ROUND = _c("read_round")

# the whole system prompt of the round check (rounds.round_check_every), which asks only whether to end the round
ROUND_CHECK = _c("round_check")

# modes with setup_prepares: setup meshes, so re-solves are new meshes and there are no fidelity levels
RUN_LAUNCHES_PREPARED = _c("run_launches_prepared")
RUN_GPU_FREE_PREPARED = _c("run_gpu_free_prepared")
ACTION_REFINE_PREPARED = _c("action_refine_prepared")
REFINE_NEAR_LIMIT_RULE_PREPARED = _c("refine_near_limit_rule_prepared")
READ_ESTIMATES_PREPARED = _c("read_estimates_prepared")
RUN_RANKING_PREPARED = _c("run_ranking_prepared")
FAILED_RESOLVE_RULE_PREPARED = _c("failed_resolve_rule_prepared")

# ---------------- the system prompt: closing ----------------
PRIORITY_SPEED = _c("priority_speed")
BE_ECONOMICAL = _c("be_economical")


def system_prompt(free=False, end_round=False, cad_review=False, refine_near_limit=False, prepared=False):
    """The system prompt of the controller. free (prompt "free" in settings/modes.csv): the model also starts the
    launches. end_round: the model may end the round. cad_review (cad_review "llm"): the model sets the picture
    review rounds, so the setting is described to it. refine_near_limit (refine_near_limit "llm"): the model is
    the one to ask for the finer solve. prepared (setup_prepares): setup meshes the part."""
    launches, gpu = RUN_LAUNCHES, RUN_GPU_FREE if free else RUN_GPU
    if prepared:
        launches, gpu = RUN_LAUNCHES_PREPARED, RUN_GPU_FREE_PREPARED if free else RUN_GPU
    runs = launches + " " + gpu
    rerun = ACTION_RERUN.replace("{from_stages}", FROM_STAGES_FREE if free else FROM_STAGES)
    variant_rule = "- " + ("" if free else VARIANT_SLOT_RULE + " ") + VARIANT_PARENT_RULE
    read_rerun = READ_RERUN + ("" if free else " " + READ_REPEAT_STOPPED)
    return "\n\n".join([
        ROLE,
        "\n".join([HEAD_RUNS, runs, RUN_GOAL, RUN_DECISION_POINTS,
                   RUN_RANKING_PREPARED if prepared else RUN_RANKING]),
        OPERATOR_MESSAGES,
        "\n".join([REPLY_FORMAT, ACTION_KEEP, rerun, ACTION_REFINE_PREPARED if prepared else ACTION_REFINE,
                   ACTION_VARIANT, ACTION_CANCEL, ACTION_STOP,
                   *([ACTION_END_ROUND] if end_round else []),
                   variant_rule, PREFER_FIX_RULE_FREE if free else PREFER_FIX_RULE,
                   FAILED_RESOLVE_RULE_PREPARED if prepared else FAILED_RESOLVE_RULE,
                   *([REFINE_NEAR_LIMIT_RULE_PREPARED if prepared else REFINE_NEAR_LIMIT_RULE]
                     if refine_near_limit else []),
                   OPTIONAL_SETTINGS]),
        "\n".join([HEAD_READING, READ_SUCCESS, READ_FACES, read_rerun, READ_ENVELOPE, READ_SPEND,
                   READ_ESTIMATES_PREPARED if prepared else READ_ESTIMATES]
                  + ([READ_CAD_REVIEW] if cad_review else []) + ([READ_ROUND] if end_round else [])),
        PRIORITY_SPEED,
        BE_ECONOMICAL,
    ])


# ---------------- the scheduling prompt (launch_scheduler "llm") ----------------
SCHEDULE_ROLE = _s("role")
SCHEDULE_PRIORITY = _s("priority")
SCHEDULE_CLOSEST = _s("closest")
SCHEDULE_FOR_A_CLOSE_ONE = _s("for_a_close_one")
FACTS_HEADING = _s("facts_heading")
FACT_LOCAL_MODEL = _s("local_model")
FACT_SOLVE_STEPS = _s("solve_steps")
FACT_SOLVE_STEPS_PREPARED = _s("solve_steps_prepared")
FACT_GPU_OUT_OF_MEMORY = _s("gpu_out_of_memory")
FACT_GPU_SLOWS_MODEL = _s("gpu_slows_model")
FACT_CPU_SOLVE = _s("cpu_solve")
FACT_NO_QUEUE = _s("no_queue")
FACT_LAUNCH_LIMITS = _s("launch_limits")
SCHEDULE_REPLY = _s("reply")

SCHEDULE_PROMPT = "\n\n".join([
    SCHEDULE_ROLE,
    "\n".join([SCHEDULE_PRIORITY, SCHEDULE_CLOSEST, SCHEDULE_FOR_A_CLOSE_ONE]),
    "\n".join([FACTS_HEADING, FACT_LOCAL_MODEL, FACT_SOLVE_STEPS, FACT_GPU_OUT_OF_MEMORY, FACT_GPU_SLOWS_MODEL,
               FACT_CPU_SOLVE, FACT_NO_QUEUE, FACT_LAUNCH_LIMITS]),
    SCHEDULE_REPLY,
])
SCHEDULE_PROMPT_PREPARED = SCHEDULE_PROMPT.replace(FACT_SOLVE_STEPS, FACT_SOLVE_STEPS_PREPARED)

# evolution.seed_hint: an earlier round's script whose results cannot be quoted (not simulated, or the criteria changed)
SEED_INTRO = _b("seed_intro")
SEED_TASK = _b("seed_task")

SEED_PASSING_INTRO = _b("seed_passing_intro")
SEED_PASSING_TASK = _b("seed_passing_task")

# ---------------- the first-launch snapshot ----------------
START_REPLY_HINT = _c("start_reply_hint")

# ---------------- the hints a launched design receives ----------------
# compose_hint: the model's short note is added to the hint the code built
CONTROLLER_NOTE = _b("controller_note")
# variant_hint, mode from_parent: the parent's script, its limits report ({fidelity} is filled in), and the task
VARIANT_PARENT_INTRO = _b("variant_intro")
VARIANT_RESULTS = _b("variant_results")
VARIANT_TASK = _b("variant_task")
