# mech_llm

Start with [OVERVIEW.md](OVERVIEW.md): the flow, which file does what, and where the costs are.

Describe a mechanical part in plain language. A cloud model turns the request into criteria and a few design ideas, a local model writes a CadQuery script for each, and the code builds and checks the geometry, picks the support and load faces, meshes the part and runs a linear static analysis. AuCaM schedules the work as one campaign per round of `design`, `setup` and `solve` stages, runs every model call of a round as a workflow of its own, and keeps the budget; a controller decides what follows each stage.

```
request ─► planner ─► criteria + N designs
                          │
          per design:  design ─► setup ─► solve
                          │        │        │
                       Builder   setup    mesh (Gmsh), input deck,
                       + CAD     agent    solve (torch-fem, on the CPU),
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
```

You also need the `aucam` package (AuCaM and `radical.asyncflow`) in the same environment.

- **Local model.** The design and setup stages use [Ollama](https://ollama.com) on `localhost:11434`:

  ```bash
  ollama pull qwen3.8:27b
  ollama create cad_llm -f Modelfile        # sets a 16384-token context
  ```

- **Cloud models.** The planner and the controller call Anthropic: set `ANTHROPIC_API_KEY`. Which role uses which model is in `settings/llm_config.json`. Choose the placement with `--profile` or `MECH_LLM_PROFILE` (`hybrid`, `all_cloud` or `all_local`).
- **Solver (required).** Solves run with torch-fem, in its own environment:

  ```bash
  python3 -m venv ~/tfem-env
  ~/tfem-env/bin/pip install torch torch-fem numpy
  ```

  Every solve runs on the CPU with `solver_threads` threads (4; multigrid-preconditioned conjugate gradient), as a subprocess (`stages/solver.py`); it was faster than the GPU's Jacobi solve on the meshes measured, so the GPU solve is gone. `MECH_LLM_SOLVER_PYTHON` points to the solver environment's python if it is somewhere else (the old name `MECH_LLM_GPU_PYTHON` still works).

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

The live view does the same from the browser (see "Watching and running from the browser").

| Option | Meaning |
|---|---|
| `--mode NAME` | Who controls the campaign: `static`, `rules`, `mixed` or `llm` (default `llm`), one column each in `settings/modes.csv` |
| `-n N` | Designs to start with (default 4) |
| `--yes` | Launch without asking for approval |
| `--active` | Any mode: the model asks the few questions that matter most, all answered in one reply. The replies set the criteria and are added to the request the planner reads |
| `--answers PATH` | With `--active`: reuse the answers saved in this file, or ask and save them there |
| `--goal N` | Stop early when N designs meet every limit (counted across rounds) |
| `--rounds N` | The most rounds to run (default 3, `settings/value_table.json` `rounds.max_rounds`); 1 turns rounds off. `static` always runs one |
| `--cad-review N` | Rebuilds the CAD picture review may ask for, 0 to 3 (0: no review; default 3). No effect in `static`; in `llm` the model may change it per design |
| `--round-check N` | `llm` only: ask the model whether to end the round after every N failed designs (default 0: never) |
| `--spending JSON` | Cap for all rounds together, for example `'{"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}'` (the default in `llm` and `mixed`, and in `rules` when it runs rounds) |
| `--profile P` | Model placement: `hybrid`, `all_cloud`, `all_local` |
| `--table PATH` | A value table other than `settings/value_table.json` |
| `--workdir DIR` | Where the run is written (default `runs/campaigns/<timestamp>`) |
| `--ui` | Set by the live view when it starts a campaign: questions are answered there, not in a terminal |
| `--intake-only` | Only read the request into criteria, save them to `intake.json`, and stop |
| `--plan-only` | Plan the designs, save `plan.json`, and stop |
| `--from-plan PATH` | Start from the criteria and designs of a saved `plan.json`, with no planner call |

In `llm` and `mixed` you can type a message to the cloud model while the campaign runs and press Enter.

### Ending a campaign or round

Type `stop` (or `q`) and press Enter while a campaign runs, in any mode, or at the plan and design prompts between rounds, to end the run. A campaign or round also ends on the goal, the failure limit, a used-up budget or the model's decision. AuCaM itself ends a campaign whose spending passes a limit, with the same 60 s for what is running. In each case nothing new starts. When the goal is met, stages still running are stopped at once. Otherwise they get 60 s (`value_table.json` `rounds.stop_grace_s`), and one that finishes in that time is kept; the others are then stopped, simulations included. Stopping kills their processes and cuts off their local model calls. A cloud call already sent is left to answer. Ctrl+C stops everything at once.

Type `pause` (or press Pause in the live view) to hold the campaign: stages already running finish, their follow-ups are queued, and nothing new starts until you type `resume`. It applies to later rounds too. A failure that lands while paused is still decided, which can cost a model call; the scheduling model is not asked while paused.

Type `discard design <id>` (any mode) to drop one design: the stage it is running is stopped at once, its process is killed and its result is thrown away.

The live view's last tile of each design says who ended it (LLM, rules, code, you or AuCaM) and why; the run folder has the same in `<design>/ended.json`.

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
| `rules` | Code: reruns with a hint inside a cap, and stops on a repeated failure. The cloud model still writes the designs' briefs, reviews the CAD pictures and works between rounds |
| `llm` | The cloud model with full control: every decision, the first-launch settings, which launch starts when; no rerun, refine or fix caps |
| `mixed` | The cloud model, at every failure and every solve, inside the value table's caps; code starts the launches; the rules answer when the model cannot |

`static` and `rules` are the baselines. Neither has a cloud controller; `static` also has no CAD picture review, so it differs from `rules` by more than who decides. In every mode a design that leaves the envelope or has material inside a keep-out box fails (`out_of_bounds`) and is not simulated. `llm` and `mixed` need a spending budget, because they end when enough designs meet every limit or compute runs out.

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

At the top of `<timestamp>/`: `ledger.csv` (AuCaM's ledger, one row per stage), `budget.json` (AuCaM's limits, totals and what it holds for running work), `console.txt`, `inbox.jsonl` (what was typed in the live view) and `prompt.json` (the question waiting for an answer, while there is one).

### Budget and ledger

Every round is its own AuCaM campaign, built from the settings as they are when the round starts, so a change you approve between rounds holds from the next round. `--spending` is the whole session's cap; `session.py` gives each round what is left of it (`round_share`), and the ledger (`ledger.py`, `ledger.csv`) is what counts. The planner and the evolution agent between rounds are plain model calls: their cost is booked in the ledger and comes off the next round's budget. Inside a round every model call runs as its own `local_call` or `cloud_call` workflow (`calls.py`), and each workflow reports its spend so far every 2 s while it runs (`meter.py`). `ledger.py` files what AuCaM charged into one row per stage of a design (and one each for planning, the controller and the evolution agent of a round).

AuCaM charges a launch the CPUs and GPUs it claims times its run time (`settings/value_table.json`, block `claims`): design and setup claim 1 CPU and 1 GPU each, so at most `capacity.gpus` (2) local model calls run at once; a solve claims its threads (4) and no GPU; a model call that a stage asks for is held by the stage, and a local call nobody asked for (the controller's, the scheduler's) claims 1 GPU. Each launch also has its own limit (`limits`). A call AuCaM will not start because the budget has no room for it ends the launch that asked for it as cancelled.

Local tokens are tracked, never limited. `python -m core.local_cost RUN_FOLDER` prints a run's local tokens, the electricity they used (GPU compute time × the watts and $/kWh in `settings/llm_config.json` `local_power`) and what the same tokens would cost on the cloud API.

### Watching and running from the browser

```bash
python -m ui.live_view                    # http://localhost:8765
python -m ui.run_flowchart [RUN_FOLDER]   # redraw the flowchart of a finished run
python -m ui.visualize RUN_FOLDER         # pictures of parts, supports and loads
```

One box at the top holds the campaign: its status, the budget bars, the "New campaign" form, its console, the question it is waiting on and what you send it (answers, messages, stop). Below it are the board and the pictures. The ledger is not shown: it is in the run folder (`ledger.csv`) and printed in the terminal. It works next to the terminal: a campaign started in a terminal can be watched and answered from the page. Start `live_view.py` from the repository root, in the campaign's environment (with `ANTHROPIC_API_KEY` set), if you want to launch from it. A campaign it starts goes on if the page or `live_view.py` is closed, and waits at a question until you answer it there.

Launching and sending work only on the default address (this machine). With `--host 0.0.0.0` other machines can watch but not act; to act from another machine, forward the port over SSH (`ssh -L 8765:localhost:8765 you@machine`).

### Starting it from a phone

`start_live_view.sh` starts the live view in the background, so a phone shortcut can run it over SSH:

```bash
bash ~/Rutgers/hpc/mech_llm/start_live_view.sh
```

An SSH command does not read your shell settings, so put the key in `~/.config/mech_llm.env` as `export ANTHROPIC_API_KEY=...` (readable by you only: `chmod 600`). What it prints goes to `runs/live_view.log`. To use the page on the phone, forward port 8765 to `localhost:8765` with an SSH app and open `http://localhost:8765`.

## The full record of a run

`<run folder>/trace.jsonl` has one JSON object per line, in order: the settings the run began with, the request, every model call (full messages and raw reply, or the error; pictures as a hash), every question and answer, every stage launch with its hint and settings, the CAD, setup and mesh checks, and the choices code makes on its own (goal checks, which result a design keeps, round end). `events.txt` and `decisions.txt` stay the readable logs; `decisions.txt` also gets the check results of each finished stage. The file holds your request and every prompt, so treat it like the run folder itself.

## Files

Run `run_campaign.py` from the top folder. The browser page and the viewers run from there too, as `python -m ui.live_view`.

```
run_campaign.py            the command: request in, campaign out
OVERVIEW.md                the map: the flow, what to read first, where to change things
campaign/                  a session and its AuCaM campaigns (one per round), the budget and ledger
  session.py, live_campaign.py, exec_campaign.py, flow_bridge.py, calls.py, budget.py, ledger.py,
  CODE_STRUCTURE.md
controller/                what follows each stage, and what starts next
  campaign_controller.py, controller_llm.py, controller_calls.py, controller_prompts.py,
  failure_rules.py, mode_rules.py, start_policy.py, campaign_log.py
agents/                    the model-driven agents
  planner.py, repair_loop.py, setup_agent.py, cad_review.py, cad_check.py, evolution.py
stages/                    design, setup and solve
  launch.py, sim_job.py, mesh_tool.py, tools.py, solver.py, results.py, pipeline.py,
  stage_schemas.py
ui/                        the browser page and the pictures
  live_view.py, live_control.py, run_flowchart.py, visualize.py
core/                      shared by all of the above
  llm.py, runner.py, meter.py, stopper.py, runlog.py, run_paths.py, schemas.py, scoring.py,
  value_table.py, defaults.py, checks.py, prompt_files.py, local_cost.py
bench/                     solve-speed and process-stop checks, run by hand
  cpu_bench.py, flow_bridge_test.py, flow_cancel_test.py, watch_procs.sh
harnesses/                 the subprocess scripts (CAD, faces, mesh, input deck, solver, pictures)
prompts/                   what each model is told, one file per model
settings/                  every number, threshold, mode rule and model choice
experiments/               the tests for the project objectives
Modelfile                  Ollama model definition
runs/                      output (git-ignored)
```

## Using the pieces on their own

Save this as `beam.py`:

```python
import cadquery as cq
result = cq.Workplane("XY").box(100, 10, 10, centered=(False, True, True))
```

Then run:

```python
from stages.tools import build
from stages.tools import describe_faces
from stages.sim_job import run_simulation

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
| `exec_campaign.run_campaign_sync(jobs, mode=...)` | One round over a list of job specs, in an AuCaM campaign of its own |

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

Cantilever from above (100 × 10 × 10 mm steel, 100 N at the tip), run with Python 3.13, CadQuery 2.8.0, Gmsh 4.15.2 and CalculiX 2.21 (the solver used at the time):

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
