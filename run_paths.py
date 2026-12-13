"""Where a run writes its files: runs/<kind>/<MMDD_HHMMSS>/, one timestamped folder per run.

    import run_paths
    folder = run_paths.new_dir("jobs")        # runs/jobs/1212_210500, created
    run_paths.stamp()                         # "1212_210500", the same style as campaign and cadcheck folders

Campaigns (run_campaign.py, runs/campaigns/<stamp>) and the picture review bench (cad_check.py,
runs/cadcheck/<stamp>) already name their folders this way. The one shared file, runs/ledger.jsonl, stays
at the top of runs/ because it spans every run.
"""
import datetime
import pathlib

RUNS = pathlib.Path("runs")


def stamp():
    return datetime.datetime.now().strftime("%m%d_%H%M%S")


def new_dir(kind):
    """Make and return runs/<kind>/<stamp>."""
    d = RUNS / kind / stamp()
    d.mkdir(parents=True, exist_ok=True)
    return d
