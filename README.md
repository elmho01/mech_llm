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

- **Cloud models.** The planner and the controller call Anthropic: set `ANTHROPIC_API_KEY`. Which role uses which model is in `llm_config.json`. Choose the placement with `--profile` or `MECH_LLM_PROFILE` (`hybrid`, `all_cloud` or `all_local`).
- **GPU solves (optional).** A solve runs on the GPU with torch-fem when the card has room, otherwise on the CPU with CalculiX (`gpu_policy.py`). Install torch-fem in a separate environment:

  ```bash
  python3 -m venv ~/tfem-env
  ~/tfem-env/bin/pip install torch torch-fem numpy
  ```

  `python gpu_solver.py` prints the GPU reading the scheduler uses. `MECH_LLM_GPU_SOLVE=0` sends every solve to CalculiX; `MECH_LLM_GPU_PYTHON` points to the GPU environment's python if it is somewhere else.

On a minimal Linux install, `import gmsh` can fail on a missing system library such as `libXft.so.2` (package `libxft2`).

## Run a campaign

```bash
python run_campaign.py "A 6061 aluminum bracket that bolts to a wall with four M6 bolts and carries 20 kg at its tip"
python run_campaign.py --prompt                    # type or paste the request when asked
```

The planner shows the criteria it settled on (a `*` marks values it assumed). Press Enter to launch, `q` to abort, or type a change and it plans again. Then the campaign runs, and the results, the cost and a flowchart are printed and saved.

| Option | Meaning |
|---|---|
| `--mode NAME` | Who controls the campaign: `static`, `rules`, `mixed` or `llm` (default `llm`), one file each in `modes/`, or a path to a mode file |
| `-n N` | Designs to start with (default 4) |
| `--yes` | Launch without asking for approval |
| `--active` | Ask about every value the planner assumed |
| `--goal N` | Stop early when N designs meet every limit |
| `--spending JSON` | Per-campaign cap, for example `'{"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}'` (that is the default in modes with the cloud controller: `llm` and `mixed`) |
| `--profile P` | Model placement: `hybrid`, `all_cloud`, `all_local` |
| `--table PATH` | A value table other than `value_table.json` |
| `--workdir DIR` | Where the run is written (default `runs/campaigns/<timestamp>`) |

In `llm` and `mixed` you can type a message to the cloud model while the campaign runs (for example `stop`) and press Enter.

### Modes

| Mode | Who decides what follows a stage |
|---|---|
| `static` | Nobody: fixed settings, no rerun, no cancel |
| `rules` | Code: reruns with a hint inside a cap, and stops on a repeated failure |
| `llm` | The cloud model with full control: every decision, the first-launch settings, which launch starts when, GPU failures; no rerun, refine or fix caps |
| `mixed` | The cloud model, at every failure and every solve, inside the value table's caps; code starts the launches and handles GPU failures; the rules answer when the model cannot |

`static` and `rules` are the baselines. `llm` and `mixed` need a spending budget, because they end when enough designs meet every limit or compute runs out.

Each mode is one file in `modes/` (`static.json`, `rules.json`, `mixed.json`, `llm.json`). Every way the modes differ is a key there: who decides after a failure and after a solve, which caps apply, who starts the launches, which controller prompt is used. `mixed` is the model inside the value table's caps, with code starting the launches; `llm` is the model with full control (it also starts every launch, and the caps are lifted). `modes/README.md` explains each key and compares the modes side by side. A new mode is a new file: `--mode my_mode` or `--mode path/to/file.json`.

### What a run writes

`runs/campaigns/<timestamp>/` holds:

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

Local tokens are tracked, never limited. `live_view.py` shows a run's local tokens, the electricity they used (GPU compute time × the watts and $/kWh in `llm_config.json` `local_power`) and what the same tokens would cost on the cloud API. `python local_cost.py RUN_FOLDER` prints the same numbers.

### Watching a run

```bash
python live_view.py                    # a live board in the browser at http://localhost:8765
python run_flowchart.py [RUN_FOLDER]   # redraw the flowchart of a finished run
python visualize.py RUN_FOLDER         # pictures of parts, supports and loads
```

## Files

```
OVERVIEW.md              the map: the flow, what to read first, where to change things
run_campaign.py          the command: request in, campaign out
planner.py               request -> criteria -> designs (the planner agent)
exec_campaign.py         the AuCaM side: workflows, campaign spec, run_campaign()
campaign_controller.py   the controller: what to launch first and what follows each stage
mode_rules.py            loads and checks the mode files (modes/<mode>.json)
modes/                   one file per controller mode (static, rules, mixed, llm); modes/README.md compares them
controller_calls.py      how the controller calls the cloud model (guards, calls in flight, one log row per answer)
budget.py                the cost cap: default limits, what a campaign has spent, whether there is room for more
value_table.py           loads and checks value_table.json
campaign_log.py          the plain-language log lines
controller_llm.py        what the cloud controller reads and may do (snapshot, actions, validation)
controller_prompts.py    every text the cloud controller is told (system prompts, hint texts), one constant per bullet
gpu_policy.py            scheduling policies: which queued launch starts next, GPU or CPU
stages.py                the design, setup and solve stages as plain functions
stage_schemas.py         run settings and the stage record
schemas.py               job spec, result record and metrics
scoring.py               limits, Pareto ranking and scores
scoring_config.json      scored objectives and weights
value_table.json         run settings, parallelism, limits, bounds and goal of a campaign
repair_loop.py           one design: the Builder writes a script, the CAD gate checks it, repair on failure
builder_llm.py           the Builder's system prompt
cad_tool.py              build a CadQuery script and gate the shape
faces.py                 face table of a STEP file
setup_agent.py           the setup agent: picks support and load faces, code checks the pick
sim_job.py               one simulation: mesh, input deck, solve, metrics (and the materials)
mesh_tool.py             meshing and the mesh gate
inp_writer.py            CalculiX input deck
solver.py                CalculiX runner
gpu_solver.py            torch-fem GPU solve
results.py               result parsing and metrics
llm.py, llm_config.json  the one LLM client, and the model per role and profile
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

**Materials** (`MATERIALS` in `sim_job.py`). These are generic placeholder values; confirm them before relying on stress results.

| Key | E (MPa) | ν | Density (t/mm³) | Yield (MPa) |
|---|---|---|---|---|
| `steel_generic` | 210000 | 0.30 | 7.85e-9 | 250 |
| `aluminum_6061` | 68900 | 0.33 | 2.70e-9 | 276 |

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
