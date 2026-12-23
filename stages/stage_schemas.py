"""Records for the stage workflows: the run settings of one launch and the record a stage returns.

A stage record is what the controller reads after a `design`, `setup` or `solve` launch. The full record is a
JSON file (record_path); AuCaM's report carries only the design_id, stage, status, reason and that path.
"""
from typing import Literal

from pydantic import Field

from core.schemas import Cost, Strict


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
    fidelity: str | None = None                   # solve only: the mesh fidelity used
    record_path: str | None = None
    try_dir: str | None = None                    # runs/<design_id>/tryN of the design this stage worked on
    script_path: str | None = None                # a failed design: the last attempt's script
    step_path: str | None = None
    script_sha: str | None = None                 # a repeated hash means the same design again
    setup_dir: str | None = None                  # setup, solve: the folder of the setup answer (setup_record.json, view.png)
    view_path: str | None = None
    geometry: dict = {}                           # design: bbox, volume, holes (face, diameter, length, centre)
    interface_faces: dict = {}                    # setup, solve: the chosen support and load faces with type and extent
    mesh: dict = {}                               # solve: node count, shortest edge and where, quality, fidelity
    choice: dict | None = None                    # setup, solve: {support_faces, load_faces}
    warnings: list[str] = []                      # solver warnings and the setup agent's doubts, as text
    signals: dict[str, bool] = {}                 # geometry_fault (setup, solve), fixable_by_setup (solve)
    result: dict | None = None                    # a ResultRecord as a dict: set when this stage fails, is cancelled or is a solve
