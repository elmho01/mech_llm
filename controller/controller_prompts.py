"""Everything the controller's cloud model is told. The wording is in prompts/controller.md and
prompts/scheduler.md (what the Builder is told on a controller's behalf: prompts/builder.md); this file only loads
it and joins it.

  system_prompt()       the system prompt of every controller decision (the first launch, a failure, a solve, an idle
                        resource); llm mode has its own wording for some parts
  SCHEDULE_PROMPT       the system prompt of the separate scheduling call (llm mode)
  START_REPLY_HINT      the reply instruction inside the first-launch snapshot
  CONTROLLER_NOTE, SEED_*, VARIANT_*   the texts of a hint that a launched design receives
"""
from core import loading

# limits on a controller reply, also written into its prompt
MAX_ACTIONS = 4
MAX_WHY = 200               # characters
MAX_ADVICE = 400

_LIMITS = {"max_actions": MAX_ACTIONS, "max_why": MAX_WHY, "max_advice": MAX_ADVICE}


def _c(name):
    return loading.fill(loading.prompt("controller", name), **_LIMITS)


def _s(name):
    return loading.fill(loading.prompt("scheduler", name), **_LIMITS)


def _b(name):
    return loading.prompt("builder", name)


# ---------------- the system prompt: who the model is ----------------
ROLE = _c("role")

# ---------------- the system prompt: how the campaign runs ----------------
HEAD_RUNS = _c("head_runs")
RUN_LAUNCHES = _c("run_launches")
RUN_GPU = _c("run_gpu")
RUN_GOAL = _c("run_goal")
RUN_DECISION_POINTS = _c("run_decision_points")
RUN_RANKING = _c("run_ranking")

# ---------------- the system prompt: the reply and the actions ----------------
REPLY_FORMAT = _c("reply_format")
ACTION_KEEP = _c("action_keep")
# {from_stages} is filled in by system_prompt(): FROM_STAGES, or FROM_STAGES_FREE in llm mode
ACTION_RERUN = _c("action_rerun")
FROM_STAGES = _c("from_stages")
FROM_STAGES_FREE = _c("from_stages_free")
ACTION_REFINE = _c("action_refine")
ACTION_VARIANT = _c("action_variant")
ACTION_CANCEL = _c("action_cancel")

# only while rounds are on
ACTION_END_ROUND = _c("action_end_round")

# ---------------- the system prompt: rules for the actions ----------------
# Rule 1 is two sentences: the slot sentence is left out in llm mode (the model sees the GPU itself)
VARIANT_SLOT_RULE = _c("variant_slot_rule")
VARIANT_PARENT_RULE = _c("variant_parent_rule")
# Rule 2: prefer a fix to a fresh variant (llm mode has no caps)
PREFER_FIX_RULE = _c("prefer_fix_rule")
PREFER_FIX_RULE_FREE = _c("prefer_fix_rule_free")
FAILED_RESOLVE_RULE = _c("failed_resolve_rule")
OPTIONAL_SETTINGS = _c("optional_settings")

# ---------------- the system prompt: reading the state ----------------
HEAD_READING = _c("head_reading")
READ_SUCCESS = _c("read_success")
READ_FACES = _c("read_faces")
READ_RERUN = _c("read_rerun")
READ_REPEAT_STOPPED = _c("read_repeat_stopped")
# (READ_REPEAT_STOPPED is left out in llm mode)
READ_ENVELOPE = _c("read_envelope")
READ_SPEND = _c("read_spend")
READ_ESTIMATES = _c("read_estimates")

READ_CAD_REVIEW = _c("read_cad_review")
# sent with ACTION_END_ROUND: what "round" in the state holds
READ_ROUND = _c("read_round")

# the whole system prompt of the round check (round_check_every), which asks only whether to end the round
ROUND_CHECK = _c("round_check")

# llm mode: the model picks the mesh numbers, so re-solves are new meshes and there are no fidelity levels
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


def system_prompt(llm, rounds, **numbers):
    """The system prompt of the controller. llm: llm mode, where the model has full control (else mixed). rounds: this
    is a round of a session, which the model may end. numbers: fix_cap, refine_margin_pct and cad_review_rounds of the
    mode, which the text quotes."""
    rerun = ACTION_RERUN.replace("{from_stages}", FROM_STAGES_FREE if llm else FROM_STAGES)
    if llm:
        runs = RUN_LAUNCHES_PREPARED + " " + RUN_GPU_FREE_PREPARED
        ranking, refine, reading = RUN_RANKING_PREPARED, ACTION_REFINE_PREPARED, READ_ESTIMATES_PREPARED
        rules = ["- " + VARIANT_PARENT_RULE, PREFER_FIX_RULE_FREE, FAILED_RESOLVE_RULE_PREPARED,
                 REFINE_NEAR_LIMIT_RULE_PREPARED]
        read_rerun = READ_RERUN
    else:
        runs = RUN_LAUNCHES + " " + RUN_GPU
        ranking, refine, reading = RUN_RANKING, ACTION_REFINE, READ_ESTIMATES
        rules = ["- " + VARIANT_SLOT_RULE + " " + VARIANT_PARENT_RULE, PREFER_FIX_RULE, FAILED_RESOLVE_RULE]
        read_rerun = READ_RERUN + " " + READ_REPEAT_STOPPED
    end_round, read_round = ([ACTION_END_ROUND], [READ_ROUND]) if rounds else ([], [])
    text = "\n\n".join([
        ROLE,
        "\n".join([HEAD_RUNS, runs, RUN_GOAL, RUN_DECISION_POINTS, ranking]),
        "\n".join([REPLY_FORMAT, ACTION_KEEP, rerun, refine, ACTION_VARIANT, ACTION_CANCEL, *end_round, *rules,
                   OPTIONAL_SETTINGS]),
        "\n".join([HEAD_READING, READ_SUCCESS, READ_FACES, read_rerun, READ_ENVELOPE, READ_SPEND, reading,
                   READ_CAD_REVIEW, *read_round]),
        PRIORITY_SPEED,
        BE_ECONOMICAL,
    ])
    return loading.fill(text, **numbers)


# ---------------- the scheduling prompt (llm mode) ----------------
SCHEDULE_ROLE = _s("role")
SCHEDULE_PRIORITY = _s("priority")
SCHEDULE_CLOSEST = _s("closest")
SCHEDULE_FOR_A_CLOSE_ONE = _s("for_a_close_one")
FACTS_HEADING = _s("facts_heading")
FACT_LOCAL_MODEL = _s("local_model")
FACT_SOLVE_STEPS = _s("solve_steps")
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
