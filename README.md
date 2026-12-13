# mech_llm

Start with [OVERVIEW.md](OVERVIEW.md): the flow, which file does what, and where the costs are.

Describe a mechanical part in plain language. A cloud model turns the request into criteria and a few design ideas, a local model writes a CadQuery script for each, and the code builds and checks the geometry, picks the support and load faces, meshes the part and runs a linear static analysis. AuCaM schedules the work as a campaign of `design`, `setup` and `solve` stages, and a controller decides what follows each stage.

```
request ─► planner ─► criteria + N designs
                          │
          per design:  design ─► setup ─► solve
                          │        │        │
                       Builder   setup    mesh (Gmsh), input deck,
                       + CAD     agent    solve (torch-fem GPU or CalculiX),
                       gate      picks    metrics
                                 faces
                          │
                    controller: rerun, refine, new variant, keep, cancel
                          │
          round over:  evolution agent ─► feedback (and changes you approve) ─► planner ─► next round
```

**Units:** mm, N, MPa. Density is in t/mm³, so mass is in tonnes.

## Setup

Run every command from the repository root. Output paths such as `runs/` are relative to it.

```bash
python3 -m venv cad-env
source cad-env/bin/activate
pip install cadquery gmsh numpy openai anthropic httpx matplotlib pydantic

sudo apt install calculix-ccx             # provides the `ccx` command
```

You also need the `aucam` package (AuCaM and `radical.asyncflow`) in the same environment.

- **Local model.** The design and setup stages use [Ollama](https://ollama.com) on `localhost:11434`:

  ```bash
  ollama pull qwen3.8:27b
  ollama create cad_llm -f Modelfile        # sets a 16384-token context
  ```

- **Cloud models.** The planner and the controller call Anthropic: set `ANTHROPIC_API_KEY`. Which role uses which model is in `settings/llm_config.json`. Choose the placement with `--profile` or `MECH_LLM_PROFILE` (`hybrid`, `all_cloud` or `all_local`).
- **GPU solves (optional).** A solve runs on the GPU with torch-fem when the card has room, otherwise on the CPU with CalculiX (`gpu_policy.py`). Install torch-fem in a separate environment:

  ```bash
  python3 -m venv ~/tfem-env
  ~/tfem-env/bin/pip install torch torch-fem numpy
  ```

  `python gpu_solver.py` prints the GPU reading the scheduler uses. `MECH_LLM_GPU_SOLVE=0` sends every solve to CalculiX; `MECH_LLM_GPU_PYTHON` points to the GPU environment's python if it is somewhere else.

On a minimal Linux install, `import gmsh` can fail on a missing system library such as `libXft.so.2` (package `libxft2`).

## Change the prompts or the rules

| To change | Edit |
|---|---|
| What a model is told | `prompts/`, one file per model (`prompts/README.md`) |
| Numbers, caps, thresholds, modes, models | `settings/` (`settings/README.md`) |
| What the rules do after a failure | `failure_rules.py` |

## Run a campaign

```bash
python run_campaign.py "A 6061 aluminum bracket that bolts to a wall with four M6 bolts and carries 20 kg at its tip"
python run_campaign.py --prompt                    # type or paste the request when asked
```

The planner shows the criteria it settled on (a `*` marks values it assumed). Press Enter to launch, `q` to abort, or type a change and it plans again. Then the campaign runs, and the results, the cost and a flowchart are printed and saved.

| Option | Meaning |
|---|---|
| `--mode NAME` | Who controls the campaign: `static`, `rules`, `mixed` or `llm` (default `llm`), one column each in `settings/modes.csv` |
| `-n N` | Designs to start with (default 4) |
| `--yes` | Launch without asking for approval |
| `--active` | Ask about every value the planner assumed |
| `--goal N` | Stop early when N designs meet every limit (counted across rounds) |
| `--rounds N` | The most rounds to run (default 3, `settings/value_table.json` `rounds.max_rounds`); 1 turns rounds off. `static` always runs one |
| `--spending JSON` | Cap for all rounds together, for example `'{"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}'` (the default in `llm` and `mixed`, and in `rules` when it runs rounds) |
| `--profile P` | Model placement: `hybrid`, `all_cloud`, `all_local` |
| `--table PATH` | A value table other than `settings/value_table.json` |
| `--workdir DIR` | Where the run is written (default `runs/campaigns/<timestamp>`) |

In `llm` and `mixed` you can type a message to the cloud model while the campaign runs and press Enter.

### Ending a campaign or round

Type `stop` (or `q`) and press Enter while a campaign runs, in any mode, or at the plan and design prompts between rounds, to end the run. A campaign or round also ends on the goal, the failure limit, a used-up budget or the model's decision. In each case nothing new starts, and stages still running get 60 s (`value_table.json` `rounds.stop_grace_s`). One that finishes in that time is kept. The others are then stopped, simulations included: their processes are killed and their local model calls cut off. A cloud call already sent is left to answer. Ctrl+C stops everything at once.

### Rounds

In `rules`, `mixed` and `llm` mode a request runs in up to three rounds. A round ends on a failure limit (4 designs dead or missing a limit; `rules` and `mixed`), when the model decides the current inputs cannot give a feasible design (`mixed` and `llm`), when its share of the budget is used (`rules`), or when nothing is left to do. Then:

1. The evolution agent reads every design's outcome and writes a plan: feedback for the planner, maybe an earlier script to start from, and proposed changes to the criteria.
2. You read the plan, then type your feedback. The agent redoes the plan with it and shows it again. Press Enter to accept the plan, `d` to drop its written feedback, or `q` to stop.
3. You approve or reject each proposed change (`y/N`). Without a terminal none is approved.
4. The planner writes the next designs and you approve them.

`--yes` skips steps 2 and 4, not step 3. A change to a limit or priority re-scores the earlier designs; a change to the geometry, load or material means they no longer count toward the goal. See `settings/modes.md`, "Rounds".

### Suggestions beyond the built-in values

In `llm` and `mixed` mode (`open_suggestions` in `settings/modes.csv`), you or a cloud model can suggest things that are not built in. Each one is shown to you and needs a yes.

- **A material that is not listed.** Name it in the request, or in your feedback on the agent's plan. The model gives its properties; check them against your datasheet. An approved one is saved in `settings/custom_materials.json`, which you can edit or delete. With `--yes` you are still asked, and without a terminal the run stops.
- **A new value for any default**, between rounds: any entry of `settings/value_table.json` (model settings, limits, caps, parallelism, goal, rounds), a spending limit, or the number of designs per round. Type it as feedback on the agent's plan (for example "allow 900 s per launch" or "use 6 designs"), or the evolution agent proposes it from the results. It holds for the rest of that session only; `settings/value_table.json` is not written.

Defaults can only change between rounds, so not in a single-round run, and not once the session has ended (for example after the last round or when the budget is used up). Fixed numbers inside the code (such as the mesh sizes of each fidelity) are not covered, and neither is a kind of analysis the system does not have.

### Modes

| Mode | Who decides what follows a stage |
|---|---|
| `static` | Nobody: fixed settings, no rerun, no cancel |
| `rules` | Code: reruns with a hint inside a cap, and stops on a repeated failure |
| `llm` | The cloud model with full control: every decision, the first-launch settings, which launch starts when, GPU failures; no rerun, refine or fix caps |
| `mixed` | The cloud model, at every failure and every solve, inside the value table's caps; code starts the launches and handles GPU failures; the rules answer when the model cannot |

`static` and `rules` are the baselines. `llm` and `mixed` need a spending budget, because they end when enough designs meet every limit or compute runs out.

The modes are the columns of `settings/modes.csv`, and each row is one rule: who decides after a failure and after a solve, which caps apply, who starts the launches, which controller prompt is used. `mixed` is the model inside the value table's caps, with code starting the launches; `llm` is the model with full control (it also starts every launch, and the caps are lifted). `settings/modes.md` explains each rule. A new mode is a new column: `--mode my_mode`.

### What a run writes

`runs/campaigns/<timestamp>/` holds `session.json` (each round's end reason, designs, your messages, the agent's feedback and the changes) and one folder `round_N/` per round, each with the files below. A single campaign (`static`, or `--rounds 1`) writes them straight into `<timestamp>/`.

| File | Content |
|---|---|
| `plan.json` | The request, the criteria and the job specs |
| `events.txt`, `decisions.txt` | The campaign in plain language |
| `decisions.jsonl` | Every decision with the snapshot it was made from |
| `controller/NNN_*.json` | The full snapshot and reply of each cloud-model decision |
| `<design_id>/stages/NN_*.json` | One record per launch |
| `<design_id>/result.json` | The design's final result |
| `flowchart.svg` | The run as a picture |

The cost of every model call, tool step and process goes to `runs/ledger.jsonl`. CPU time is measured per process, GPU time is the local model's compute time (Ollama) and the GPU solve's time in torch-fem's linear solver, and each launch reports its spend so far to AuCaM every 2 s while it runs (`meter.py`).

Local tokens are tracked, never limited. `live_view.py` shows a run's local tokens, the electricity they used (GPU compute time × the watts and $/kWh in `settings/llm_config.json` `local_power`) and what the same tokens would cost on the cloud API. `python local_cost.py RUN_FOLDER` prints the same numbers.

### Watching a run

```bash
python live_view.py                    # a live board in the browser at http://localhost:8765
python run_flowchart.py [RUN_FOLDER]   # redraw the flowchart of a finished run
python visualize.py RUN_FOLDER         # pictures of parts, supports and loads
```

## Files

```
OVERVIEW.md              the map: the flow, what to read first, where to change things
prompts/                 what each model is told, one file per model
settings/                every number, threshold, mode rule and model choice
prompt_files.py          loads prompts/
checks.py                loads settings/checks.json
failure_rules.py         what the rules do after a failed stage
run_campaign.py          the command: request in, campaign out
planner.py               request -> criteria -> designs (the planner agent)
session.py               the rounds of one request: budget per round, your feedback, approvals, what starts the next round
evolution.py             the evolution agent: reviews a round, writes feedback, proposes changes to the criteria
defaults.py              the default values that may be changed with your approval, and the checks on a new one
exec_campaign.py         the AuCaM side: workflows, campaign spec, run_campaign()
campaign_controller.py   the controller: what to launch first and what follows each stage
mode_rules.py            reads and checks the mode table (settings/modes.csv)
controller_calls.py      how the controller calls the cloud model (guards, calls in flight, one log row per answer)
budget.py                the cost cap: default limits, what a campaign has spent, whether there is room for more
value_table.py           loads and checks settings/value_table.json
campaign_log.py          the plain-language log lines
controller_llm.py        what the cloud controller reads and may do (snapshot, actions, validation)
controller_prompts.py    joins the controller's prompts from prompts/controller.md and scheduler.md
gpu_policy.py            scheduling policies: which queued launch starts next, GPU or CPU
stages.py                the design, setup and solve stages as plain functions
stage_schemas.py         run settings and the stage record
schemas.py               job spec, result record and metrics
scoring.py               limits, Pareto ranking and scores
repair_loop.py           one design: the Builder writes a script, the CAD gate checks it, repair on failure
builder_llm.py           loads the Builder's system prompt from prompts/builder.md
cad_tool.py              build a CadQuery script and gate the shape
faces.py                 face table of a STEP file
setup_agent.py           the setup agent: picks support and load faces, code checks the pick
sim_job.py               one simulation: mesh, input deck, solve, metrics (and the materials)
mesh_tool.py             meshing and the mesh gate
inp_writer.py            CalculiX input deck
solver.py                CalculiX runner
gpu_solver.py            torch-fem GPU solve
results.py               result parsing and metrics
llm.py                   the one LLM client
ledger.py                cost ledger
meter.py                 a running launch's spend so far, reported to AuCaM while it runs
local_cost.py            local tokens priced two ways: electricity, and the API price of the same tokens
runner.py                runs subprocesses (and the scripts in harnesses/), booking their measured CPU time
harnesses/               the subprocess scripts (CAD, faces, mesh, input deck, GPU, pictures)
pipeline.py              run_job(): one job spec to one result record, without AuCaM
live_view.py, run_flowchart.py, visualize.py, resource_monitor.py   optional viewers
Modelfile                Ollama model definition
runs/                    output (git-ignored)
```

## Using the pieces on their own

Save this as `beam.py`:

```python
import cadquery as cq
result = cq.Workplane("XY").box(100, 10, 10, centered=(False, True, True))
```

Then run:

```python
from cad_tool import build
from faces import describe_faces
from sim_job import run_simulation

cad = build("beam.py", "beam.step")

for face in describe_faces("beam.step")["faces"]:
    print(face)                           # face 1 is at x=0, face 2 at x=100

rec = run_simulation("beam.step", cad["volume_mm3"],
                     support_faces=[1], load_faces=[2],
                     load_force_n=(0, 0, -100),
                     material="steel_generic", fidelity="medium")

print(rec["status"], rec["metrics"])
```

Results go to `beam_sim/`. The other entry points:

| Function | Purpose |
|---|---|
| `repair_loop.run_design(brief, ...)` | A valid STEP file from a text brief, or a failed record |
| `setup_agent.run_setup(job, step_path, cad_volume_mm3, ...)` | The model picks the faces; with `solve=True` it also simulates and repairs |
| `pipeline.run_job(job, ...)` | One job spec to one result record: design, setup, simulate, retry |
| `exec_campaign.run_campaign_sync(jobs, mode=...)` | A campaign over a list of job specs (what `run_campaign.py` calls) |

`run_simulation()` returns a record (also saved as `sim_record.json`) with `status`, `stage`, `error`, `inputs`, `faces`, `mesh`, `inp`, `solver_status`, `metrics`, `warnings` and `cost`. Bad inputs and stage failures come back as a `failed` record with a readable `error`, not as an exception.

**Materials** (`MATERIALS` in `sim_job.py`). These are typical handbook values; confirm them for your stock before relying on stress results.

| Key | E (MPa) | ν | Density (t/mm³) | Yield (MPa) |
|---|---|---|---|---|
| `steel_generic` | 210000 | 0.30 | 7.85e-9 | 250 |
| `aluminum_6061` | 68900 | 0.33 | 2.70e-9 | 276 |
| `stainless_304` (annealed) | 193000 | 0.29 | 8.00e-9 | 207 |
| `titanium_6al4v` (annealed) | 110000 | 0.31 | 4.43e-9 | 827 |
| `copper_c11000` (half hard) | 120000 | 0.34 | 8.90e-9 | 260 |
| `brass_c36000` (half hard) | 100000 | 0.31 | 8.50e-9 | 140 |
| `wood_oak` (white oak) | 12300 | 0.37 | 0.76e-9 | 51.3 |
| `wood_maple` (sugar maple) | 12600 | 0.42 | 0.71e-9 | 54.0 |
| `wood_douglas_fir` (coast) | 13400 | 0.29 | 0.54e-9 | 49.9 |
| `wood_pine` (eastern white) | 8500 | 0.33 | 0.39e-9 | 33.1 |

Materials you approved that are not in this table are in `settings/custom_materials.json` (see "Suggestions beyond the built-in values").

Wood values are along the grain, and the analysis treats every material as the same in all directions. Wood is far softer and weaker across the grain, so wood results are optimistic wherever the load crosses it.

## Verification

Cantilever from above (100 × 10 × 10 mm steel, 100 N at the tip), run with Python 3.13, CadQuery 2.8.0, Gmsh 4.15.2 and CalculiX 2.21:

| Fidelity | Elements | Max displacement (mm) | Peak von Mises (MPa) |
|---|---|---|---|
| coarse | 433 | 0.1907 | 53.9 |
| medium | 1820 | 0.1909 | 56.0 |
| fine | 3619 | 0.1910 | 59.5 |
| Beam theory | | 0.1905 (0.1920 with shear) | 60.0 (nominal bending at root) |

Displacement is within about 1% of beam theory at all three levels. Peak stress keeps rising with refinement, as expected near a fully fixed edge, so do not treat it as converged.

## Known limitations

- **Generated code is not sandboxed.** `harnesses/cad_harness.py` executes model-written Python with your user permissions. The subprocess and timeout do not restrict file or network access.
- **Only support singularities are excluded from the safety factor.** Sharp inside corners still raise the design stress with refinement. A real weak spot within `singular_radius_mm` of a support is not counted.
- **Supports are modelled stiffer than a real bolt.** The setup prompt tells the agent to treat bolted or pinned holes as their whole bore faces, which are fixed or loaded over the full surface. Deflection comes out low.
- **The singularity radius is a starting value.** The automatic radius (1.5 times the support hole radius) has not been checked against reference parts.
- **Analysis scope is narrow:** linear static, one material, one total force vector, and the same blocked directions on all support faces.
- **Mesh convergence is not checked automatically.** Compare `coarse`, `medium` and `fine` yourself for stress.
