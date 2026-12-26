"""Run run_experiments_v3_1.ipynb from a terminal, using its own cells.

    cad-env/bin/python experiments/run_terminal.py          O2a only
    cad-env/bin/python experiments/run_terminal.py all      every run cell (report cells are skipped)

Finished runs are skipped, as in the notebook.
"""
import json
import os
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
os.chdir(REPO)
cells = ["".join(c["source"]) for c in json.loads((REPO / "experiments/run_experiments_v3_1.ipynb").read_text())["cells"]
         if c["cell_type"] == "code"]
setup = next(c for c in cells if "import run_v3" in c)
if "all" in sys.argv[1:]:
    chosen = [c for c in cells if c != setup and not c.lstrip().startswith("report(")]
else:
    chosen = [c for c in cells if "o2a/{part}" in c]

scope = {}
for code in [setup, *chosen]:
    exec(code, scope)
