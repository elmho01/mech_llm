"""The controller modes: settings/modes.csv, one row per rule and one column per mode, read into a ModeRules.

    table = read_table()                    # {"llm": {"after_failure": "llm", ...}, ...}: the cells as text
    rules = load_mode("llm")                # that column, converted and checked
    rules.after_failure                     # "llm"

Every difference in behaviour between static, rules, mixed and llm is a row of the table; the code reads the
rules and never compares mode names. The numbers a mode uses (caps, temperature steps, timeouts, bounds) stay in
settings/value_table.json, and what the cloud model is told is in prompts/controller.md. settings/modes.md explains
every rule.

A new mode is a new column: --mode takes its heading. A value outside the lists below, a missing rule, an unknown
rule, or a combination the code cannot run raises ModeError when the mode is loaded.
"""
import csv
import pathlib
from dataclasses import dataclass, fields

MODES_CSV = pathlib.Path(__file__).parent.parent / "settings" / "modes.csv"
NOTE_COLUMN = "what_it_does"            # for the reader of the table; not a mode

# the allowed values of each rule that is not true or false
CHOICES = {
    "first_launch_settings": ("table", "llm"),
    "after_failure": ("stop", "rules", "llm"),
    "after_solve": ("keep", "llm", "llm_if_flagged"),
    "no_answer_on_failure": ("stop", "rules"),
    "refine_near_limit": ("off", "code", "llm"),
    "rerun_temperature_step": ("none", "rule_reruns", "after_any_rerun"),
    "launch_scheduler": ("fifo", "llm"),
    "prompt": ("standard", "free"),
    "model_sets_solver_threads": ("never", "after_operator_message", "always"),
    "cad_review": ("table", "llm", "off"),
}
ROUND_ENDS = ("llm", "budget_share")     # what the list round_end may hold


class ModeError(ValueError):
    """A mode that cannot be run."""


@dataclass(frozen=True)
class ModeRules:
    """One mode, as its column says. See settings/modes.md for each rule."""
    name: str
    # who decides
    cloud_controller: bool                 # the cloud model controls the campaign (planner, review, evolution use it anyway)
    first_launch_settings: str             # table | llm
    after_failure: str                     # stop | rules | llm
    routine_failures_to_rules: tuple       # "stage:reason" failures the rules take before the model ("*" any)
    after_solve: str                       # keep | llm | llm_if_flagged
    no_answer_on_failure: str              # stop | rules: when the model gives no usable answer on a failure
    refine_near_limit: str                 # off | code | llm: who asks for a finer solve of a result near a limit
    rerun_temperature_step: str            # none | rule_reruns | after_any_rerun
    operator_messages: bool                # typed lines go to the model
    planner_variants: bool                 # a fresh variant asks the planner for a new design
    # who runs the machine, and which limits apply
    launch_scheduler: str                  # fifo | llm: who says which queued launch starts
    prompt: str                            # standard | free: controller_prompts.system_prompt(free)
    caps: bool                             # rerun, token, refine and fix caps, and the GPU-slot rule for variants
    stop_repeats: bool                     # stop a repeated script or face choice; refuse an identical launch
    rerun_from_solve: bool                 # rerun may start from the solve
    model_sets_solver_threads: str         # never | after_operator_message | always
    cad_review: str                        # table | llm | off: who sets cad_review_rounds (off: no picture review)
    round_end: tuple                       # what ends a round of a session ("llm", "budget_share"); empty: one round
    open_suggestions: bool                 # new materials and changes to default values may be proposed, for approval
    free_questions: bool                   # --active: the model may ask any question, not only about assumed values
    setup_prepares: bool                   # setup checks the faces with a cloud model, meshes and writes the deck
    path: str = ""

    @property
    def free_prompt(self):
        return self.prompt == "free"


def read_table(path=MODES_CSV):
    """The table as {mode: {rule: cell text}}. The first row is "rule" and the mode names; then one row per rule.
    Rows whose first cell is blank or starts with "_" are skipped, and so is the what_it_does column."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:         # utf-8-sig: a spreadsheet may add a mark
            rows = [[c.strip() for c in row] for row in csv.reader(f)]
    except (OSError, ValueError, csv.Error) as e:
        raise ModeError(f"{path}: cannot read it: {e}") from e
    if not rows or not rows[0] or rows[0][0] != "rule":
        raise ModeError(f"{path}: the first row must be: rule, then one column per mode")
    columns = [(name, i) for i, name in enumerate(rows[0]) if i and name and name != NOTE_COLUMN]
    table = {name: {} for name, _ in columns}
    if len(table) != len(columns):
        raise ModeError(f"{path}: two columns have the same mode name")
    for row in rows[1:]:
        if not row or not row[0] or row[0].startswith("_"):
            continue
        rule = row[0]
        for name, i in columns:
            if rule in table[name]:
                raise ModeError(f"{path}: the rule {rule!r} has two rows")
            table[name][rule] = row[i] if i < len(row) else ""
    return table


def _value(cell, kind):
    """A cell as the type ModeRules wants. A value that does not fit is left for check() to refuse."""
    text = cell.lower()                                     # a spreadsheet saves TRUE and FALSE in capitals
    if kind is tuple:                                       # a list: "a; b", or none
        return () if text in ("", "none") else tuple(x.strip() for x in text.split(";") if x.strip())
    if kind is bool:
        return {"true": True, "false": False}.get(text, cell)
    return text


def mode_names():
    """The modes --mode offers: the columns of the table."""
    return tuple(sorted(read_table()))


def load_mode(mode):
    """The ModeRules of a mode name (a column of settings/modes.csv), or a ModeRules (returned as is)."""
    if isinstance(mode, ModeRules):
        return mode
    table = read_table()
    if mode not in table:
        raise ModeError(f"no mode {mode!r}: the modes are {', '.join(sorted(table))} (columns of {MODES_CSV})")
    cells, where = table[mode], f"{MODES_CSV}, column {mode}"
    kinds = {f.name: f.type for f in fields(ModeRules) if f.name not in ("name", "path")}
    missing, unknown = sorted(set(kinds) - set(cells)), sorted(set(cells) - set(kinds))
    if missing or unknown:
        raise ModeError(f"{where}: " + "; ".join(
            ([f"missing rules {missing}"] if missing else []) + ([f"unknown rules {unknown}"] if unknown else [])))
    rules = ModeRules(name=mode, path=str(MODES_CSV), **{k: _value(cells[k], kind) for k, kind in kinds.items()})
    problems = check(rules)
    if problems:
        raise ModeError(f"{where}: " + "; ".join(problems))
    return rules


def check(r):
    """Reasons the code cannot run this mode; empty when it can."""
    out = []
    for key, allowed in CHOICES.items():
        if getattr(r, key) not in allowed:
            out.append(f"{key} is {getattr(r, key)!r}, not one of {allowed}")
    for key in ("cloud_controller", "operator_messages", "planner_variants", "caps", "stop_repeats",
                "rerun_from_solve", "open_suggestions", "free_questions", "setup_prepares"):
        if not isinstance(getattr(r, key), bool):
            out.append(f"{key} must be true or false")
    for pat in r.routine_failures_to_rules:
        if not isinstance(pat, str) or ":" not in pat:
            out.append(f"routine_failures_to_rules entry {pat!r} is not 'stage:reason'")
    for trigger in r.round_end:
        if trigger not in ROUND_ENDS:
            out.append(f"round_end entry {trigger!r} is not one of {ROUND_ENDS}")
    if "llm" in r.round_end and not r.cloud_controller:
        out.append("round_end llm needs cloud_controller true")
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
        if r.launch_scheduler == "llm" or r.prompt == "free":
            out.append("launch_scheduler llm and prompt free need cloud_controller true")
        if not r.caps or r.rerun_from_solve or r.model_sets_solver_threads != "never":
            out.append("without the cloud model, caps must be true, rerun_from_solve false and "
                       "model_sets_solver_threads never (rules_action always applies the caps)")
        if r.after_failure == "stop" and r.rerun_temperature_step != "none":
            out.append("after_failure stop makes no reruns: rerun_temperature_step must be none")
    if r.refine_near_limit == "llm" and not r.cloud_controller:
        out.append("refine_near_limit llm needs cloud_controller true")
    if r.setup_prepares and not (r.cloud_controller and r.refine_near_limit in ("off", "llm")):
        out.append("setup_prepares needs cloud_controller true and refine_near_limit off or llm (code cannot pick "
                   "a finer fidelity: there are none)")
    if r.free_questions and not r.cloud_controller:
        out.append("free_questions needs cloud_controller true")
    if r.no_answer_on_failure == "rules" and not r.cloud_controller:
        out.append("no_answer_on_failure rules needs cloud_controller true")
    if (r.launch_scheduler == "llm") != (r.prompt == "free"):
        out.append("launch_scheduler llm and prompt free go together: the free prompt tells the model it starts "
                   "the launches")
    if r.cad_review == "llm" and not r.cloud_controller:
        out.append("cad_review llm needs cloud_controller true (the cloud model sets the rounds)")
    if r.rerun_temperature_step == "rule_reruns" and not (r.routine_failures_to_rules or r.no_answer_on_failure == "rules"):
        out.append("rerun_temperature_step rule_reruns needs a way for the rules to decide (routine_failures_to_rules "
                   "or no_answer_on_failure rules)")
    return out
