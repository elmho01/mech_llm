# MechLLM

A multi-agent workflow that turns a plain-language request into designed, simulated and ranked mechanical parts. A cloud model plans the designs, a local model writes the CadQuery scripts, the parts are meshed and solved with torch-fem, and AuCaM schedules all work under a budget.

Units are mm, N and MPa.

## Setup (once)

Linux, Python 3.12, a running [Ollama](https://ollama.com), an Anthropic API key and a GPU for the local model (developed on an RTX 3090). Use a new terminal with no other Python environment active (`deactivate` leaves one). The first two commands download the code into a `mech_llm` folder, and every command after them runs from that folder, the repository root.

```bash
# get the code
git clone https://github.com/elmho01/mech_llm
cd mech_llm

# main environment (created inside mech_llm)
python3 -m venv cad-env
source cad-env/bin/activate
pip install cadquery==2.8.0 gmsh==4.15.2 numpy==2.5.5 pandas==3.1.2 matplotlib==3.11.2 pydantic==2.14.4 anthropic==2.17.0 radical.asyncflow==0.8.0 rhapsody-py==0.8.0

# AuCaM, the campaign manager, used from source at a fixed commit (newer ones change its interface)
# It is downloaded next to mech_llm, not inside it (the clone is skipped if it is already there)
[ -d ../campaign_manager ] || git clone -b devel https://github.com/radical-project/campaign_manager ../campaign_manager
git -C ../campaign_manager checkout 814dc3e
echo "$(realpath ../campaign_manager/src)" > "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/aucam_src.pth"

# solver environment (in the home folder)
python3 -m venv ~/tfem-env
~/tfem-env/bin/pip install torch==2.15.0 torch-fem==0.15.1 numpy==2.5.5

# local model
ollama pull qwen3.8:27b
ollama create cad_llm -f Modelfile
```

If the `mech_llm` folder is deleted or cloned again, `cad-env` and past runs go with it. Open a new terminal and set up again.

On a minimal Linux install, `import gmsh` can fail on `libXft.so.2`. Installing the `libxft2` package fixes it.

## Run a campaign

In a terminal in the `mech_llm` folder, assuming cad-env is activated:

```bash
export ANTHROPIC_API_KEY=your-key

python run_campaign.py "An aluminum 6061 wall bracket. It bolts to a wall with two M6 holes and carries a 200 N downward load 80 mm out from the wall. It must fit within 100 x 60 x 60 mm, weigh under 150 g, deflect under 0.5 mm and have a safety factor of at least 2."
```

To watch the run in a browser, start the live view in a separate terminal, also in the `mech_llm` folder, and open http://localhost:8765:

```bash
source cad-env/bin/activate
python -m ui.live_view
```

In the first terminal, the run goes as follows:

1. The planner shows the requirements it read from the request. A `*` marks an assumed value. Press Enter to launch, type a change to plan again, or `q` to quit.
2. The designs are built and simulated.
3. Between rounds, the proposed feedback is shown. Type your own feedback, or press Enter to accept it.
4. Results, cost and a flowchart are printed and saved.

Type `stop` and press Enter to end a run early.

### Modes

| `--mode` | Who decides what happens after each step |
|---|---|
| `static` | Fixed sequence, no reruns (one round) |
| `rules` | Code: reruns failures within set limits |
| `mixed` (default) | Rules for routine failures, the cloud model for the rest (the "LLM-steered" mode) |
| `llm` | The cloud model decides everything |

### Common options

| Option | Effect | Default |
|---|---|---|
| `--prompt` | Type or paste the request when asked | |
| `-n N` | Designs to start with | 4 |
| `--goal N` | Stop once N designs meet every limit | 3 |
| `--rounds N` | Most rounds to run | 3 (`static`: 1) |
| `--active` | Answer clarifying questions before planning | off |
| `--yes` | No approval prompts | off |
| `--spending JSON` | Budget for the whole run | `'{"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}'` (`static`: none) |

`python run_campaign.py --help` lists the rest.

## Look at the results

A run is written to `runs/campaigns/<timestamp>/`.

| File | Content |
|---|---|
| `session.json` | Each round's designs and feedback |
| `round_N/plan.json` | Request, requirements and planned designs |
| `round_N/events.txt` | The round in plain language |
| `round_N/<design_id>/result.json` | A design's final result |
| `ledger.csv` | Time and cost of each step |
| `trace.jsonl` | Every model call, question and step |

A single-round run has no `round_N` folders.

```bash
python -m ui.run_flowchart RUN_FOLDER      # redraw a run's flowchart
python -m stages.pictures RUN_FOLDER       # pictures of parts, supports and loads
```

## Tests

```bash
python experiments/test_checks.py          # automated tests
python experiments/mesh_check.py           # stress on three mesh levels
```

## Settings

| To change | Edit |
|---|---|
| Which model does each job, token prices | `settings/llm_config.json` |
| Materials | `settings/materials.csv` |
| What each model is told | `prompts/` |
| Mode behavior and limits | `controller/` |

See `settings/README.md` and `prompts/README.md` for details.

## Folders

| Folder | Content |
|---|---|
| `agents/` | Planner, CAD builder, CAD review, setup, between-round feedback |
| `campaign/` | Rounds, AuCaM campaigns, budget and ledger |
| `controller/` | The four modes |
| `stages/`, `harnesses/` | Design, setup and solve, and the programs they run |
| `core/`, `ui/` | Shared code, browser view |
| `experiments/` | The paper's experiments (`run_experiments_v3_1.ipynb`); the test prompts and true values are kept outside the repository |
| `inventor_rnd1_complete/` | Parts checked in Autodesk Inventor |
| `report/` | The paper |

**Warning:** the model-written CAD scripts run with your user permissions and are not sandboxed.
