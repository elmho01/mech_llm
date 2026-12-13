"""The controller modes: one settings file per mode in modes/, read into a ModeRules.

    rules = load_mode("llm")                # modes/llm.json
    rules = load_mode("my_try.json")        # or any file of the same shape
    rules.after_failure                     # "llm"

Every difference in behaviour between static, rules, mixed and llm is a key in these files; the code reads the
keys and never compares mode names. The numbers a mode uses (caps, temperature steps, timeouts, bounds) stay in
value_table.json, and what the cloud model is told stays in controller_prompts.py. modes/README.md explains every
key and compares the modes side by side.

A new mode is a new file in modes/: --mode takes its name. A key with a value outside the lists below, a missing
key, an unknown key, or a combination the code cannot run raises ModeError when the file is loaded.
"""
import json
import pathlib
from dataclasses import dataclass, fields

MODES_DIR = pathlib.Path(__file__).parent / "modes"

# the allowed values of each key that is not true or false
CHOICES = {
    "first_launch_settings": ("table", "llm"),
    "after_failure": ("stop", "rules", "llm"),
    "after_solve": ("keep", "llm", "llm_if_flagged"),
    "no_answer_on_failure": ("stop", "rules"),
    "rerun_temperature_step": ("none", "rule_reruns", "after_any_rerun"),
    "launch_scheduler": ("gpu_memory", "llm"),
    "prompt": ("standard", "free"),
    "model_sets_solver_threads": ("never", "after_operator_message", "always"),
    "gpu_solve_handling": ("code", "llm"),
    "cad_review": ("table", "llm"),
}


class ModeError(ValueError):
    """A mode file that cannot be run."""


@dataclass(frozen=True)
class ModeRules:
    """One mode, as its file says. See modes/README.md for each key."""
    name: str
    # who decides
    cloud_controller: bool                 # the cloud model is called at all
    first_launch_settings: str             # table | llm
    after_failure: str                     # stop | rules | llm
    routine_failures_to_rules: tuple       # "stage:reason" failures the rules take before the model ("*" any)
    after_solve: str                       # keep | llm | llm_if_flagged
    no_answer_on_failure: str              # stop | rules: when the model gives no usable answer on a failure
    rerun_temperature_step: str            # none | rule_reruns | after_any_rerun
    operator_messages: bool                # typed lines go to the model
    planner_variants: bool                 # a fresh variant asks the planner for a new design
    # who runs the machine, and which limits apply
    launch_scheduler: str                  # gpu_memory | llm: who says which queued launch starts
    prompt: str                            # standard | free: controller_prompts.system_prompt(free)
    caps: bool                             # rerun, token, refine and fix caps, and the GPU-slot rule for variants
    stop_repeats: bool                     # stop a repeated script or face choice; refuse an identical launch
    rerun_from_solve: bool                 # rerun may start from the solve
    model_sets_solver_threads: str         # never | after_operator_message | always
    gpu_solve_handling: str                # code | llm: memory wait, retry and CalculiX fallback, or the model
    cad_review: str                        # table | llm: who sets cad_review_rounds, the value table (a rule) or the model
    path: str = ""

    @property
    def free_prompt(self):
        return self.prompt == "free"


def mode_names():
    """The modes --mode offers: one per file in modes/."""
    return tuple(sorted(p.stem for p in MODES_DIR.glob("*.json")))


def _path(mode):
    p = pathlib.Path(mode)
    if p.suffix == ".json":
        return p
    p = MODES_DIR / f"{mode}.json"
    if not p.exists():
        raise ModeError(f"no mode {mode!r}: the modes are {', '.join(mode_names())} (files in {MODES_DIR})")
    return p


def _clean(block):
    return {k: v for k, v in block.items() if not str(k).startswith("_")}


def load_mode(mode):
    """The ModeRules of a mode name (modes/<name>.json), a path to a mode file, or a ModeRules (returned as is)."""
    if isinstance(mode, ModeRules):
        return mode
    path = _path(mode)
    try:
        raw = _clean(json.loads(path.read_text()))
    except (OSError, ValueError) as e:
        raise ModeError(f"{path}: cannot read it: {e}") from e
    names = {f.name for f in fields(ModeRules)} - {"name", "path"}
    missing, unknown = sorted(names - set(raw)), sorted(set(raw) - names)
    if "llm_control" in unknown or "full_control" in unknown:
        raise ModeError(f"{path}: llm_control and full_control are gone: llm always has full control, and mixed "
                        "is the capped mode. Set the keys directly (modes/README.md).")
    if missing or unknown:
        raise ModeError(f"{path}: " + "; ".join(
            ([f"missing keys {missing}"] if missing else []) + ([f"unknown keys {unknown}"] if unknown else [])))
    raw["routine_failures_to_rules"] = tuple(raw["routine_failures_to_rules"])
    rules = ModeRules(name=path.stem, path=str(path), **raw)
    problems = check(rules)
    if problems:
        raise ModeError(f"{path}: " + "; ".join(problems))
    return rules


def check(r):
    """Reasons the code cannot run this mode; empty when it can."""
    out = []
    for key, allowed in CHOICES.items():
        if getattr(r, key) not in allowed:
            out.append(f"{key} is {getattr(r, key)!r}, not one of {allowed}")
    for key in ("cloud_controller", "operator_messages", "planner_variants", "caps", "stop_repeats",
                "rerun_from_solve"):
        if not isinstance(getattr(r, key), bool):
            out.append(f"{key} must be true or false")
    for pat in r.routine_failures_to_rules:
        if not isinstance(pat, str) or ":" not in pat:
            out.append(f"routine_failures_to_rules entry {pat!r} is not 'stage:reason'")
    if out:
        return out
    if r.cloud_controller:
        if r.after_failure != "llm" or r.after_solve == "keep":
            out.append("with cloud_controller true, after_failure must be llm and after_solve llm or llm_if_flagged")
        if r.rerun_temperature_step == "after_any_rerun":
            out.append("rerun_temperature_step after_any_rerun is for modes without the cloud model")
    else:
        if r.after_failure == "llm" or r.after_solve != "keep" or r.first_launch_settings != "table":
            out.append("without the cloud model (cloud_controller false), after_failure must be stop or rules, "
                       "after_solve keep and first_launch_settings table")
        if r.operator_messages or r.planner_variants or r.routine_failures_to_rules:
            out.append("operator_messages, planner_variants and routine_failures_to_rules need cloud_controller true")
        if r.launch_scheduler == "llm" or r.prompt == "free" or r.gpu_solve_handling == "llm":
            out.append("launch_scheduler, prompt and gpu_solve_handling llm or free need cloud_controller true")
        if not r.caps or r.rerun_from_solve or r.model_sets_solver_threads != "never":
            out.append("without the cloud model, caps must be true, rerun_from_solve false and "
                       "model_sets_solver_threads never (rules_action always applies the caps)")
        if r.after_failure == "stop" and r.rerun_temperature_step != "none":
            out.append("after_failure stop makes no reruns: rerun_temperature_step must be none")
    if r.no_answer_on_failure == "rules" and not r.cloud_controller:
        out.append("no_answer_on_failure rules needs cloud_controller true")
    if (r.launch_scheduler == "llm") != (r.prompt == "free"):
        out.append("launch_scheduler llm and prompt free go together: the free prompt tells the model it starts "
                   "the launches")
    if r.cad_review == "llm" and not (r.cloud_controller and r.prompt == "free"):
        out.append("cad_review llm needs cloud_controller true and prompt free (the free prompt describes the setting)")
    if r.rerun_temperature_step == "rule_reruns" and not (r.routine_failures_to_rules or r.no_answer_on_failure == "rules"):
        out.append("rerun_temperature_step rule_reruns needs a way for the rules to decide (routine_failures_to_rules "
                   "or no_answer_on_failure rules)")
    return out
