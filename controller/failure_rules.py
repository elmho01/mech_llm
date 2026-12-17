"""The rules: what code does after a failed stage, with no model (mode rules, and the routine failures of mixed).

Change the decisions here. The numbers are in settings/value_table.json (rules.rerun_cap), the retry wording in
prompts/builder.md and prompts/setup.md, and which failures go to these rules in settings/modes.csv
(after_failure, routine_failures_to_rules).
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from stages.pipeline import retry_prompt
from stages.stage_schemas import StageRecord
from stages.launch import design_hint, length_hint, setup_hint

if TYPE_CHECKING:
    from controller.campaign_controller import DesignState


@dataclass
class Action:
    kind: str                  # next, rerun, stop, done (and in the llm log: none, defaults)
    stage: str | None = None   # next, rerun: the stage to launch
    hint: str | None = None
    why: str = ""


def read_script(path):
    try:
        return pathlib.Path(path).read_text()
    except (OSError, TypeError):
        return None


def rules_action(st: DesignState, rec: StageRecord, rules: dict) -> Action:
    """What the rules-only controller does after a failed stage. Pure: reads the design state and the failed
    stage record, returns an Action (rerun or stop). A reason that a new design could cure (run_job's
    geometry_fault: a missing interface, a failed face list, a failed mesh) reruns the design with the same
    retry text run_job uses; a rejected or unreadable setup answer, or a solver failure that a new face choice
    could cure, reruns the setup. A model error, a timeout and anything else stop (a design launch that got no
    reply has no script to retry from)."""
    if st.reruns >= rules["rerun_cap"]:
        return Action("stop", why=f"rerun cap of {rules['rerun_cap']} reached")
    if rec.stage == "design":
        if rec.reason == "builder_length":
            return Action("rerun", "design", length_hint(), f"design failed: {rec.reason}")
        script = read_script(rec.script_path)
        if script is None:
            return Action("stop", why=f"design failed with no script to retry from: {rec.reason}")
        return Action("rerun", "design", design_hint(script, rec.error, rec.reason), f"design failed: {rec.reason}")
    if rec.signals.get("geometry_fault"):
        script = read_script(st.design.script_path if st.design else None)
        if script is None:
            return Action("stop", why="geometry fault but the design script is missing")
        return Action("rerun", "design", retry_prompt(script, rec.error), f"geometry fault: {rec.reason}")
    if rec.stage == "setup" and rec.reason == "invalid_choice":
        return Action("rerun", "setup", setup_hint(rec.error), "setup: invalid_choice")
    if rec.stage == "solve" and rec.reason == "simulation" and rec.signals.get("fixable_by_setup"):
        return Action("rerun", "setup", setup_hint(rec.error), "solve failed, a new face choice could cure it")
    return Action("stop", why=f"no rule for reason {rec.reason!r} at stage {rec.stage}")
