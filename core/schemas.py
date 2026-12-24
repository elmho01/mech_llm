"""The data records of a run, checked by pydantic: the brief, one design's job and result, and the settings and record of
one stage launch.

Units are mm, N, MPa and grams.
"""
import uuid
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.materials import MATERIALS

T = TypeVar("T")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Box(Strict):
    x: list[float] = Field(min_length=2, max_length=2)
    y: list[float] = Field(min_length=2, max_length=2)
    z: list[float] = Field(min_length=2, max_length=2)

    @field_validator("x", "y", "z")
    @classmethod
    def ordered(cls, v):
        if v[0] >= v[1]:
            raise ValueError("expected [min, max] with min < max")
        return v


class Priorities(Strict):
    mass: float = Field(ge=0, le=1)
    stiffness: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def sums_to_one(self):
        if abs(self.mass + self.stiffness - 1) > 0.01:
            raise ValueError("priority weights must sum to 1")
        return self


class Tagged(Strict, Generic[T]):
    value: T
    source: Literal["stated", "assumed"]   # stated: from the request or a human answer


def _check_load(v):
    if not any(v):
        raise ValueError("load must be non-zero")
    return v


def _check_material(v):
    if v not in MATERIALS:
        raise ValueError(f"unknown material {v!r}; use one of {list(MATERIALS)}")
    return v


class BriefFields(Strict):
    """The nine tagged fields. This is what the intake LLM must return."""
    envelope: Tagged[Box]
    interfaces: Tagged[str]
    keep_out: Tagged[list[Box]]
    load: Tagged[list[float]]
    material: Tagged[str]
    max_disp_mm: Tagged[float]
    max_mass_g: Tagged[float]
    min_safety_factor: Tagged[float]
    priorities: Tagged[Priorities]

    @model_validator(mode="after")
    def physical(self):
        if not self.interfaces.value.strip():
            raise ValueError("interfaces is empty")
        if len(self.load.value) != 3:
            raise ValueError("load must be [fx, fy, fz]")
        _check_load(self.load.value)
        _check_material(self.material.value)
        for k in ("max_disp_mm", "max_mass_g", "min_safety_factor"):
            if getattr(self, k).value <= 0:
                raise ValueError(f"{k} must be positive")
        return self




def load_point_text(point):
    """"x = 80, y = 30" for [80, 30, None]."""
    return ", ".join(f"{a} = {v:g}" for a, v in zip("xyz", point) if v is not None)


class Brief(BriefFields):
    """A locked campaign brief. `request` is added by code. `frame` comes from the planner."""
    request: str = ""
    frame: str = ""    # coordinate frame, e.g. "Wall is the plane x=0 ..."
    load_point: list[float | None] = []    # [x, y, z] where the force acts, null: not compared; []: spread

    def assumed(self):
        return [k for k in BriefFields.model_fields if getattr(self, k).source == "assumed"]


class Requirements(Strict):
    """Brief values without tags, copied into every job spec by code."""
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    frame: str
    envelope: Box
    interfaces: str
    keep_out: list[Box]
    load: list[float]
    load_point: list[float | None] = []
    material: str
    max_disp_mm: float
    max_mass_g: float
    min_safety_factor: float
    priorities: Priorities

    @classmethod
    def from_brief(cls, brief: Brief):
        values = {k: getattr(brief, k).value for k in BriefFields.model_fields}
        return cls(frame=brief.frame, load_point=brief.load_point, **values).model_copy(deep=True)


class ParamRange(Strict):
    name: str
    min: float
    max: float

    @model_validator(mode="after")
    def ordered(self):
        if self.min > self.max:
            raise ValueError(f"{self.name}: min is above max")
        return self


class PlanItem(Strict):
    """What the planner LLM writes for one design. It has no requirement fields on purpose."""
    intent: str                       # one line: the design idea
    prompt: str                       # instructions for the Builder
    param_ranges: list[ParamRange]
    parent_ids: list[str]
    setup_prompt: str = ""            # instructions for the setup agent; empty for hand-written jobs


class JobSpec(PlanItem):
    design_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    round: int = Field(ge=1)
    requirements: Requirements
    support_dofs: list[Literal[1, 2, 3]] = [1, 2, 3]
    fidelity: Literal["coarse", "medium", "fine"] = "coarse"
    attempt_budget: int = Field(default=2, ge=1)
    seed: int | None = None
    request: str = ""      # the user's original request, in their words; the picture reviewer (cad_check.py) reads it

    @classmethod
    def from_plan(cls, brief: Brief, item: PlanItem, round: int, **settings):
        return cls(**item.model_dump(), round=round,
                   requirements=Requirements.from_brief(brief), request=brief.request, **settings)

    def builder_prompt(self):
        r = self.requirements
        env = ", ".join(f"{a} {lo:g} to {hi:g}" for a, (lo, hi) in
                        (("x", r.envelope.x), ("y", r.envelope.y), ("z", r.envelope.z)))
        lines = [r.frame,
                 f"Design idea: {self.intent}", self.prompt, "",
                 "Requirements (must be met):",
                 f"- Envelope in mm: {env}",
                 f"- Interfaces: {r.interfaces}",
                 f"- Total load (fx, fy, fz) in N: {tuple(r.load)}",
                 f"- Material: {r.material}",
                 f"- Maximum deflection: {r.max_disp_mm:g} mm",
                 f"- Maximum mass: {r.max_mass_g:g} g",
                 f"- Minimum safety factor: {r.min_safety_factor:g}",
                 f"- Priority weights: mass {r.priorities.mass:g}, stiffness {r.priorities.stiffness:g}"]
        if r.load_point:
            lines.append(f"- The force acts at {load_point_text(r.load_point)} (mm). The part may extend past this spot.")
        for k in r.keep_out:
            lines.append(f"- Keep empty: x {k.x}, y {k.y}, z {k.z}")
        if self.param_ranges:
            lines.append("Suggested parameter ranges:")
            lines += [f"- {p.name}: {p.min:g} to {p.max:g}" for p in self.param_ranges]
        return "\n".join(lines).strip()


class Metrics(Strict):
    mass_g: float | None = None
    max_disp_mm: float | None = None
    stiffness_n_per_mm: float | None = None
    peak_stress_mpa: float | None = None
    design_stress_mpa: float | None = None
    stress_p99_mpa: float | None = None
    excluded_node_fraction: float | None = None
    safety_factor: float | None = None
    equilibrium_residual: float | None = None
    singular_radius_mm: float | None = None    # distance from supports ignored for the safety factor


class Cost(Strict):
    cloud_tokens: int = 0
    local_tokens: int = 0
    cpu_core_s: float = 0.0
    gpu_s: float = 0.0
    usd: float = 0.0


class ResultRecord(Strict):
    design_id: str
    round: int
    status: Literal["success", "failed", "cancelled"]
    stage: str                                 # last stage reached; for "cancelled", the stage that did not start
    reason: str | None = None                  # short label for failures and cancels, for counting by type
    resume_at: Literal["design", "setup"] | None = None   # cancelled only: the stage before the one that did not start
    job_attempts: int = 0                      # designs made (or reused) by the pipeline call that wrote this record
    error: str | None = None                   # excerpt, at most 1500 characters
    attempts: int = 0
    step_path: str | None = None
    step_sha: str | None = None
    support_faces: list[int] = []
    load_faces: list[int] = []
    mesh: dict | None = None
    solver_status: Literal["not_run", "failed", "finished"] = "not_run"
    metrics: Metrics = Field(default_factory=Metrics)
    warnings: list[str] = []
    confirm_margin: float | None = None        # set when a result this close to a limit still needs a finer solve
    view_path: str | None = None               # picture of the supports and loads, if one was drawn
    seconds: dict[str, float] = {}             # wall time of this pipeline call: design, setup, simulate, total
    cost: Cost = Field(default_factory=Cost)   # what was used on this design_id

    @model_validator(mode="after")
    def consistent(self):
        if self.status == "success":
            m = self.metrics
            if None in (m.mass_g, m.max_disp_mm, m.safety_factor):
                raise ValueError("a successful record needs mass_g, max_disp_mm and safety_factor")
        elif self.status == "failed" and not self.error:
            raise ValueError("a failed record needs an error")
        return self


def design_reason(design_rec: dict) -> str:
    """Label for a failed design: the last attempt's error class, or builder_length when the
    reply was cut off at the context limit."""
    attempts = design_rec.get("attempts", [])
    last = attempts[-1] if attempts else {}
    if last.get("finish_reason") == "length":
        return "builder_length"
    return last.get("error_class") or "no_attempts"


def result_from_records(job: JobSpec, design_rec: dict, sim_rec: dict | None = None,
                        cost: dict | None = None, view_path: str | None = None,
                        reason: str | None = None) -> ResultRecord:
    """Join the records of run_design() and solve_deck() into one result record.
    reason: label for a failure; a failed design gets one from design_reason()."""
    attempts = design_rec.get("attempts", [])
    last = attempts[-1] if attempts else {}
    out = dict(design_id=job.design_id, round=job.round, attempts=len(attempts),
               cost=Cost(**(cost or {})), view_path=view_path)
    if design_rec["status"] != "success":
        return ResultRecord(status="failed", stage="design", reason=reason or design_reason(design_rec),
                            error=str(last.get("error") or "no attempts")[-1500:], **out)
    out.update(step_path=design_rec["script_path"].removesuffix(".py") + ".step",
               step_sha=last.get("step_sha"))
    if sim_rec is None:
        return ResultRecord(status="failed", stage="simulate", reason=reason or "simulation_not_run",
                            error="simulation not run", **out)

    m = dict(sim_rec.get("metrics") or {})
    mass_t = m.pop("mass_t", None)
    m["mass_g"] = None if mass_t is None else mass_t * 1e6
    out.update(mesh=sim_rec.get("mesh"), solver_status=sim_rec.get("solver_status", "not_run"),
               support_faces=sim_rec["inputs"]["support_faces"],
               load_faces=sim_rec["inputs"]["load_faces"],
               metrics=Metrics(**m), warnings=sim_rec.get("warnings", []))
    ok = sim_rec["status"] == "success"
    return ResultRecord(status="success" if ok else "failed", stage=sim_rec.get("stage") or "simulate",
                        reason=None if ok else (reason or "simulation"),
                        error=None if ok else str(sim_rec.get("error"))[-1500:], **out)


# ---------------- one stage launch ----------------
class RunSettings(Strict):
    """How one launch is carried out (Tier 3 of the run settings). Static and rules-only modes
    take these from value_table.json; the LLM controller chooses them per launch, inside the bounds
    of controller_llm.DEFAULT_BOUNDS.

    One stage workflow is one attempt, so the attempt counts default to 1.
    """
    design_attempts: int = Field(1, ge=1)         # Builder attempts in one design launch
    design_temperature: float = Field(0.4, ge=0)
    seed: int | None = None                       # None: the job spec's seed
    setup_attempts: int = Field(1, ge=1)          # setup agent answers; 1 also turns its double-check off
    setup_temperature: float = Field(0.1, ge=0)
    use_schema: bool = True
    view: bool | None = None                      # draw setup/view.png; None follows MECH_LLM_VIEWS=1
    timeout_s: int = Field(300, ge=1)             # for each model call of design and setup, and each of mesh, input deck and solve
    fidelity: Literal["coarse", "medium", "fine"] = "coarse"
    max_nodes: int | None = Field(None, ge=1)  # None: no node limit
    profile: str | None = None                    # hybrid, all_cloud, all_local; None: the default
    solver_threads: int = Field(1, ge=1)          # CPU threads of a solve launch; also its CPU claim
    cad_review_rounds: int = Field(0, ge=0)       # design: picture review of the new design and at most this many rebuilds (0: off; cad_review.py)
    # setup_prepares (settings/modes.csv): setup also checks the face choice with the setup_check model, meshes and
    # writes the input deck, and solve only solves. The three mesh numbers are None where that model picks them;
    # their ranges are in settings/checks.json (setup_check). fidelity is not used then.
    setup_prepares: bool = False
    elements_across: float | None = Field(None, gt=0)    # elements across the shortest edge of the part
    node_budget: int | None = Field(None, ge=1)          # about how many nodes the whole part may come to
    size_floor_mm: float | None = Field(None, gt=0)      # smallest element size


class StageRecord(Strict):
    design_id: str
    stage: Literal["design", "setup", "solve"]
    launch_id: str                                # names this launch
    launch_no: int = 1                            # the nth launch of this stage for this design
    status: Literal["success", "failed", "cancelled"]
    reason: str | None = None                     # as in ResultRecord.reason
    error: str | None = None                      # at most 1500 characters
    settings: RunSettings
    hint_given: bool = False
    started_at: float = 0.0                       # epoch seconds
    ended_at: float = 0.0
    seconds: dict[str, float] = {}                # design: {design}; setup: {setup}; solve: {simulate}
    spend: Cost = Field(default_factory=Cost)     # what this launch and its model calls used
    tokens: dict[str, int] = {}                   # {prompt, completion} of this launch's model calls
    llm_calls: int = 0
    fidelity: str | None = None                   # setup, solve: the mesh level (None in llm mode)
    record_path: str | None = None
    try_dir: str | None = None                    # runs/<design_id>/tryN of the design this stage worked on
    script_path: str | None = None                # a failed design: the last attempt's script
    step_path: str | None = None
    script_sha: str | None = None                 # a repeated hash means the same design again
    setup_dir: str | None = None                  # setup, solve: the folder of the setup answer (setup_record.json, view.png)
    view_path: str | None = None
    geometry: dict = {}                           # design: bbox, volume, holes (face, diameter, length, centre)
    interface_faces: dict = {}                    # setup, solve: the chosen support and load faces with type and extent
    mesh: dict = {}                               # setup, solve: node count, shortest edge and where, quality, fidelity
    choice: dict | None = None                    # setup, solve: {support_faces, load_faces}
    warnings: list[str] = []                      # solver warnings and the setup agent's doubts, as text
    signals: dict[str, bool] = {}                 # geometry_fault (setup, solve), fixable_by_setup
    result: dict | None = None                    # a ResultRecord as a dict: set when this stage fails, is cancelled or is a solve
