# mech_llm

A local LLM writes CadQuery scripts for mechanical parts. The code builds and checks the geometry, then meshes it and runs a linear static analysis: the matrix is assembled on the CPU and solved on the GPU with torch-fem, with CalculiX as the fallback.

```
brief ─► LLM ─► CadQuery script ─► build + geometry gate ─► STEP
                     ▲                      │
                     └──── repair loop ─────┘

STEP ─► face table ─► mesh (Gmsh) ─► input deck ─► solve (ccx) ─► metrics
```

`run_job()` in `pipeline.py` joins the two halves: job spec in, result record out, with the setup agent choosing the faces. The pieces can still be called on their own: `run_design()` stops at a valid STEP file, and `run_simulation()` takes support and load faces that you choose.

**Units:** mm, N, MPa. Density is in t/mm³, so mass is in tonnes.

## Setup

Run all commands from the repository root. Output paths such as `runs/` are relative to it.

```bash
python3 -m venv cad-env
source cad-env/bin/activate
pip install cadquery gmsh numpy openai httpx matplotlib
pip install pandas ipython ipykernel      # only for sandbox.ipynb

sudo apt install calculix-ccx             # provides the `ccx` command
```

GPU solves need an NVIDIA GPU and torch-fem in a separate environment:

```bash
python3 -m venv ~/tfem-env
~/tfem-env/bin/pip install torch torch-fem numpy
```

A solve runs on the GPU if the card has memory for it, else on the CPU with CalculiX (`gpu_policy.py`). In `--mode llm` the controller decides what the GPU does, putting solutions close to the limits ahead of new designs. A mesh over 150,000 nodes waits for the GPU instead. `python gpu_solver.py` prints the reading AuCaM and the controller LLM use. Without them, or with `MECH_LLM_GPU_SOLVE=0`, CalculiX solves everything on the CPU. `MECH_LLM_GPU_PYTHON` points to the environment's python if it is somewhere else. `python gpu_solve_test.py` compares the two solvers on finished runs.

On a minimal Linux install, `import gmsh` can fail on a missing system library such as `libXft.so.2` (package `libxft2`).

The design loop also needs [Ollama](https://ollama.com) serving on `localhost:11434`:

```bash
ollama pull qwen3.8:27b
ollama create cad_llm -f Modelfile        # sets a 16384-token context
```

The simulation half does not need Ollama.

## Quick start: simulate a cantilever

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

Results go to `beam_sim/`.

## CAD functions

### `build(script_path, step_path, timeout_s=60)` in `cad_tool.py`

Runs a CadQuery script in a subprocess, exports STEP and applies the geometry gate. The script must assign a `cq.Workplane` to a variable named `result`.

The gate requires a shape that passes `isValid()`, exactly one solid and a positive volume.

| Outcome | Returned fields |
|---|---|
| Script error or timeout | `ok=False`, `stage="script"`, `error` |
| Script ran | `ok`, `stage="gate"`, `problems`, `valid`, `n_solids`, `volume_mm3`, `bbox_mm` |

The gate does not check the part against the brief (envelope, hole count, dimensions).

### `generate(brief, temperature=0.2)` in `builder_llm.py`

Sends one request to the `cad_llm` model and returns `(code, usage)`. `usage` holds the token counts. The module's `SYSTEM` prompt sets the script rules (millimeters, one solid, output in `result`) and gives short CadQuery API notes.

### `run_design(brief, max_attempts=2, workdir="runs", temperature=0.4, parent_context=None, seed=None)` in `repair_loop.py`

Generates one design with bounded repair. Each attempt asks the model for a script and calls `build()`. On failure, the previous reply and the error are sent back for a corrected script.

- `parent_context`: extra text appended to the brief, used to vary an earlier design.
- `seed`: attempt `k` uses `seed + k`.
- Returns a record with `design_id`, `status` (`success` or `failed`) and `attempts`. Successful records also have `result` and `script_path`.

Files written:

| Path | Content |
|---|---|
| `runs/<design_id>/attemptK.py`, `attemptK.step` | Script and geometry for each attempt (STEP only if export succeeded) |
| `runs/<design_id>/record.json` | The returned record |
| `runs/attempts.jsonl` | One row per attempt: outcome, error class, tokens, timings, file hashes, seed |

Helpers in the same module:

| Function | Purpose |
|---|---|
| `extract_code(text)` | Takes the Python code block out of a model reply |
| `make_feedback(res)` | Turns a failed `build()` result into a repair prompt |
| `error_class(res)` | Short failure label for counting failure types |
| `sha(path)` | First 12 characters of the file's SHA-256, or `None` if missing |

### `run_rounds(brief, label="run", n_per_round=5, n_rounds=3, max_attempts=2, use_parent=True)` in `rounds.py`

Runs several rounds of designs, one at a time. With `use_parent=True`, each round after the first is asked to vary the best script from the latest round that had a valid design. With `use_parent=False` (the control arm), every design starts from the brief alone.

"Best" means fewest repair attempts, then fewest completion tokens (`sort_key`). It says nothing about mechanical performance.

Returns the history list and writes `runs/rounds_<label>_<parent|control>.jsonl` and `.json`. Seeds derive from `SEED0 = 12345`. `parent_context(script_text)` builds the variation prompt.

### `cad_gen_bench.py`

Benchmark over eight briefs in `SCENARIOS`: `l_bracket`, `slotted_plate`, `filleted_block`, `bolt_flange`, `stepped_shaft`, `u_channel`, `angled_hole` and `motor_mount`. Each runs with and without a parent, for 240 designs and up to 480 model calls at the defaults.

```bash
python cad_gen_bench.py
```

## Simulation functions

### `run_simulation(...)` in `sim_job.py`

The main entry point. It checks the inputs, lists the faces, meshes, writes the input deck, solves and computes metrics.

| Argument | Default | Meaning |
|---|---|---|
| `step_path` | required | STEP file to analyze |
| `cad_volume_mm3` | required | Volume from `build()`, used for the mesh check and mass |
| `support_faces` | required | Face numbers held fixed |
| `load_faces` | required | Face numbers that carry the force |
| `load_force_n` | required | Total force `(fx, fy, fz)` in N |
| `material` | `"steel_generic"` | Key in `MATERIALS`, or a dict with the same fields |
| `support_dofs` | `(1, 2, 3)` | Blocked directions on the supports: 1=x, 2=y, 3=z |
| `fidelity` | `"coarse"` | `coarse`, `medium` or `fine` |
| `workdir` | `<step name>_sim/` | Output folder, by default next to the STEP file |
| `timeout_s` | `120` | Limit for each of the mesh, input deck and solve stages (face listing uses 60) |
| `singular_radius_mm` | `None` | Stress closer than this to a support node is left out of the safety factor. `None` uses `singular_factor` times the radius of the largest support hole, and 3 mm when no support face is a hole. The value used and its basis (`hole`, `default` or `given`) are in `inputs` and in `metrics.singular_radius_mm` |
| `singular_factor` | `1.5` | Multiplier for the automatic radius. A starting value, not yet checked against the reference parts |

It returns a record and saves it as `sim_record.json`:

| Field | Content |
|---|---|
| `status`, `stage`, `error` | `success` or `failed`, the stage reached, and the reason for failure |
| `inputs` | Echo of the arguments |
| `faces`, `mesh`, `inp` | Output of each stage reached |
| `solver_status` | `not_run`, `failed` or `finished` |
| `metrics` | See `compute_metrics()` |
| `warnings` | Non-fatal problems |
| `cost` | `mesh_s`, `solve_s` (wall-clock seconds) |

Bad inputs and stage failures that the tools detect come back as a `failed` record with a readable `error`.

**Materials** (`MATERIALS`). These are generic placeholder values; confirm them before relying on stress results.

| Key | E (MPa) | ν | Density (t/mm³) | Yield (MPa) |
|---|---|---|---|---|
| `steel_generic` | 210000 | 0.30 | 7.85e-9 | 250 |
| `aluminum_6061` | 68900 | 0.33 | 2.70e-9 | 276 |

### `describe_faces(step_path, timeout_s=60)` in `faces.py`

Returns `{"ok": True, "faces": [...]}`. Each face has `face` (the number used for supports and loads), `type`, `area_mm2`, `center_mm` and `extent_mm`. Face numbers belong to one geometry, so list them again for every new part. On failure the result is `{"ok": False, "error": ...}`.

### `mesh(step_path, msh_path, fidelity="coarse", size_floor=0.5, timeout_s=60, cad_volume_mm3=None, vol_tol=0.01, sicn_floor=0.05)` in `mesh_tool.py`

Builds a mesh of 10-node tetrahedra with Gmsh.

- Maximum element size = shortest CAD edge ÷ elements across, and never below `size_floor`. Minimum size is a quarter of that.
- `FIDELITY` sets elements across: coarse 2, medium 3, fine 4.
- A small fillet or chamfer shortens the shortest edge and can raise the element count sharply.

The mesh gate fails on any other volume element type, an empty mesh, inverted elements, minimum quality (SICN) below `sicn_floor`, or, when `cad_volume_mm3` is given, a volume difference above `vol_tol`. The result includes node and element counts, quality statistics, sizes used and `mesh_s`.

### `write_inp(msh_path, inp_path, support_faces, load_faces, load_force_n, material, support_dofs=(1, 2, 3), timeout_s=60)` in `inp_writer.py`

Writes the CalculiX input deck (`C3D10` elements, one linear `*STATIC` step) and a matching `.spec.json`. `material` must be a dict here, such as `MATERIALS["steel_generic"]`.

The total force is spread over the load faces by area, as nodal forces on the mid-edge nodes of the quadratic surface triangles. Returns node, element, support-node and load-node counts, plus `load_area_mm2`.

### `run_ccx(inp_path, timeout_s=300, ccx_cmd="ccx", n_cpus=1)` in `solver.py`

Deletes any old `.dat` file, then runs CalculiX in the deck's folder with `OMP_NUM_THREADS=n_cpus` and `CCX_NPROC_EQUATION_SOLVER=1`: the multithreaded equation solver gave wrong results in 10 of 200 solves, so only the other parts of ccx use the extra threads. It reports failure on a timeout, a missing executable, a nonzero exit code, an `*ERROR` line or no `Job finished` line. On success it returns `solve_s` and `dat_path`.

### `parse_dat(path)` in `results.py`

Reads a CalculiX `.dat` file into `{(kind, set_name): array}`, where `kind` is `displacements`, `stresses` or `total force`.

### `compute_metrics(dat_path, frd_path, nodes_path, material, cad_volume_mm3, load_force_n, singular_radius_mm=3.0, eq_tol=1e-3)` in `results.py`

| Metric | Definition |
|---|---|
| `mass_t` | CAD volume × density |
| `max_disp_mm` | Largest displacement magnitude over all nodes |
| `stiffness_n_per_mm` | Force ÷ mean load-face displacement along the force; `None` if that displacement is not positive |
| `peak_stress_mpa` | Largest nodal von Mises stress anywhere, singularities included |
| `design_stress_mpa` | Largest nodal von Mises stress at least `singular_radius_mm` from every support node |
| `stress_p99_mpa` | 99th percentile of integration-point von Mises stress |
| `excluded_node_fraction` | Share of nodes inside the excluded region |
| `safety_factor` | Yield strength ÷ design stress |
| `equilibrium_residual` | Size of (reaction + applied force) ÷ applied force |

A residual above `eq_tol` fails the run.

### `check_convergence(...)` in `converge.py`

Solves a part at coarse, medium and fine, and compares the last two levels (displacement within 2%, design stress within 7%). Stress that keeps climbing across all three meshes without its steps shrinking is also reported as not converged. See `step4_test.py` for cases with hand calculations.

## Setup agent

### `run_setup(job, step_path, cad_volume_mm3, ...)` in `setup_agent.py`

The LLM in the `setup` role picks support and load faces from the face table. The force, material, blocked directions and fidelity come from the job spec.

| Step | What happens |
|---|---|
| Code check | Faces exist, no face is both support and load, face type and hole diameter agree with what the model says the interface is. Rejections are fed back |
| Double-check | Asked once each: a reported missing interface, and one combined question about doubts: unpicked cylinders the same size as picked ones or touching them (for example the other half of a split bore), holes much longer than wide (over 4 diameters), a support far from the other supports (needs three holes). None of these is proof, and a repeated answer is accepted with a warning |
| Solve repair | A failure in the input deck, solver or equilibrium check goes back to the model. Mesh and face-listing failures and timeouts do not |

`max_attempts=3` limits the model's answers (a double-check adds one); `max_attempts=1` turns all feedback off. The returned `sim` fits `result_from_records()`, and a record is saved as `setup_record.json`. `setup_agent.py` does not read any answer key. For now, `step5_test.py` scores its choices against the temporary test keys in `briefs.json`.

## Visualization

`visualize.py` draws a part in four views with support faces in blue, loaded faces in red, face numbers and an arrow for the force direction. It does not show stress or deflection.

```bash
python visualize.py                       # every record under runs/
python visualize.py some/folder --watch   # any folder, drawing new records as they appear
python visualize.py part.step             # plain picture with face numbers
python visualize.py part.step --support 1 --load 2 --force 0 0 -100
```

It reads `setup_record.json`, `sim_record.json` and design `record.json` files at any depth. A picture goes next to its record, or into `--out DIR`, and a scanned folder gets `views.html`.

| Function | Purpose |
|---|---|
| `render(step_path, out_path, support_faces, load_faces, load_force_n, ...)` | Draws one part; returns `ok` with `path` or `error` |
| `render_record(path, out_path=None)` | Draws from one record file |
| `render_tree(root, out_dir=None, redo=False)` | Draws every record under a folder |

In the pipeline, `run_setup(..., view=True)` or `MECH_LLM_VIEWS=1` saves `view.png` with each setup record and logs the drawing time in the ledger as `view`. A failed drawing does not change the result. Drawing runs in a subprocess (`harnesses/view_harness.py`).

## Shared infrastructure

### `run_harness(name, args, timeout_s=60)` in `runner.py`

Runs `harnesses/<name>_harness.py` in a separate Python process, so a crash or hang in CadQuery or Gmsh does not take down the caller. The harness prints JSON as its last line. Returns `{"ok": True, "data": ...}` or `{"ok": False, "error": ...}`.

| Harness | Used by | Job |
|---|---|---|
| `cad_harness.py` | `build()` | Execute the script, export STEP, measure the shape |
| `faces_harness.py` | `describe_faces()` | List faces with Gmsh |
| `mesh_harness.py` | `mesh()` | Size, generate and score the mesh |
| `inp_harness.py` | `write_inp()` | Convert the mesh to a CalculiX deck |

### `write_run_config(path="runs/run_config.json", **extra)` in `run_config.py`

Records the model name and digest, Ollama version, CadQuery version, Python version and any extra fields. Nothing calls it automatically, so call it at the start of a run you want to reproduce.

## Verification

Cantilever from the quick start (100 × 10 × 10 mm steel, 100 N at the tip), run with Python 3.13, CadQuery 2.8.0, Gmsh 4.15.2 and CalculiX 2.21:

| Fidelity | Elements | Max displacement (mm) | Peak von Mises (MPa) |
|---|---|---|---|
| coarse | 433 | 0.1907 | 53.9 |
| medium | 1820 | 0.1909 | 56.0 |
| fine | 3619 | 0.1910 | 59.5 |
| Beam theory | | 0.1905 (0.1920 with shear) | 60.0 (nominal bending at root) |

Displacement is within about 1% of beam theory at all three levels. Peak stress keeps rising with refinement, as expected near a fully fixed edge, so do not treat it as converged.

## Known limitations

- **Generated code is not sandboxed.** `cad_harness.py` executes model-written Python with your user permissions. The subprocess and timeout do not restrict file or network access.
- **Only support singularities are excluded from the safety factor.** Sharp inside corners still raise the design stress with refinement; `check_convergence()` flags this. A real weak spot within `singular_radius_mm` of a support is not counted.
- **Supports are modelled stiffer than a real bolt.** The setup prompt tells the agent to treat bolted or pinned holes as their whole bore faces, which are fixed or loaded over the full surface. Deflection comes out low, and face scores were measured with that hint in the prompt.
- **The singularity radius is a starting value.** The automatic radius (1.5 times the support hole radius) has not been checked against the reference parts.
- **Analysis scope is narrow:** linear static, one material, one total force vector, and the same blocked directions on all support faces.
- **The mesh-convergence check is not automatic.** `run_simulation()` also runs the solver on one thread, with no argument to change it.

## Repository layout

```
builder_llm.py     LLM client and system prompt
cad_tool.py        build and geometry gate
repair_loop.py     one design with bounded repair
rounds.py          multi-round generation
cad_gen_bench.py   benchmark briefs
faces.py           face table
mesh_tool.py       meshing and mesh gate
inp_writer.py      CalculiX input deck
solver.py          ccx runner (fallback)
gpu_solver.py      GPU solve with torch-fem; reads free GPU memory and loaded models
gpu_policy.py      AuCaM scheduling policies: the LLM starts launches (llm mode), solves go to the CPU when the GPU has no room
results.py         result parsing and metrics
sim_job.py         end-to-end simulation job and materials
setup_agent.py     LLM face selection, code check and solve repair
visualize.py       pictures of parts, supports, loads and force
runner.py          subprocess harness runner
run_config.py      run provenance
harnesses/         scripts run in subprocesses
sandbox.ipynb      development tests and experiments
Modelfile          Ollama model definition
runs/              output (git-ignored)
```

## Pipeline: one job spec to one result record

### `run_job(job, workdir="runs/jobs", cancel=None, profile=None, setup_attempts=3, job_attempts=2, start_at="design", view=None, parent_context=None, sim_timeout_s=300)` in `pipeline.py`

Runs design, setup and simulation for one `JobSpec` and always returns a `ResultRecord` (status `success`, `failed` or `cancelled`). An exception anywhere becomes a failed record with reason `exception`; Ctrl-C is not caught.

| Stage | What runs | Failure `reason` |
|---|---|---|
| `design` | `run_design()` with `job.attempt_budget` Builder attempts | last attempt's error class, or `builder_length` when the reply hit the context limit |
| `setup` / `faces` | `run_setup()`: face table, face choice, code check | `faces`, `interface_missing`, `invalid_choice`, `repeated_choice`, `llm_error` |
| `mesh`, `inp`, `solve`, `results` | `run_simulation()`, inside the setup agent's repair loop | `simulation`; `stage` names where it stopped |

- Force, material, `support_dofs`, `fidelity` and `seed` come from the job spec. The pipeline does not compare results with the limits; that is the scoring step.
- **Retry.** If setup fails because a face for a required interface is missing (`interface_missing`), the face list failed (`faces`) or the mesh failed, the previous script and the failure are sent back to the Builder and the job runs again from design, like the CAD repair loop. `job_attempts` is the number of designs (default 2; 1 turns it off). A confused setup agent, a solver or model error and any timeout are not retried this way.
- **Cancel.** `cancel` is a `threading.Event`, or a function returning a falsy value, `True` or a reason string. It is checked before design, before setup and before every mesh-and-solve, so a stage that has started finishes. A cancelled record has `status="cancelled"`, `stage` is the stage that did not start, and `resume_at` is the stage before it. `run_job(job, start_at=record.resume_at)` goes back to that stage: `"design"` makes a new design, `"setup"` redoes the setup on the newest saved design. Use the same `workdir` and run from the same folder.
- `view`: draws `setup/view.png`; the path is stored in the record as `view_path`. A failed drawing never changes the result.
- `cost`: the ledger total for the `design_id`, over every call made under it (retries, redos and reruns included).
- `seconds`: wall time of this call for `design`, `setup`, `simulate` and `total` (setup excludes the simulations it launched).
- Files: `runs/jobs/<design_id>/` holds `job.json`, `result.json` and a `tryN/` folder per design with `tryN/<design_id>/` (`attemptK.py/.step`, `record.json`) and `tryN/setup/` (a setup redone on the same design is `setup_2`, `setup_3`, ...).

`python step6_test.py offline` checks the stage joins, retry, cancel and failures with the real CAD, face lister and solver and a faked model. `python step6_test.py run CASE ...` (or `--all`) runs real models on the test briefs.
