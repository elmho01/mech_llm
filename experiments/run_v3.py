"""Plumbing for run_experiments_v3_1.ipynb. The notebook says what to run; this does it.

    run(name, case, flags)    is  run_campaign.py "<request of case>" --workdir runs/experiment_v3_1/<name> --yes <flags>
    second_round(part, ...)   is  round2_from.py on the part's one-round run (O2b)
    report(section)           runs analysis_v3.py and shows its plots

run() also answers the --active questions, skips runs that are already finished, and notes which commit each run was
made with.
"""
import getpass
import json
import os
import pathlib
import re
import shlex
import signal
import subprocess
import time

import truth as T

REPO = T.REPO
PY = str(REPO / "cad-env/bin/python")
OUT = "runs/" + os.environ.get("EXPERIMENT", "experiment_v3_1")      # relative to the repository

REDO = False            # False: a finished run is left alone. True: it moves to runs/experiment_v3_1/old/ and runs again
AUTO_ANSWER = True      # --active questions are answered from the true values. False: you are asked in the notebook

PROMPTS = T.load_prompts()
TRUTH = T.load_truth()
PARTS = sorted((n.split(".")[0] for n in PROMPTS if re.fullmatch(r"test\d+\.full", n)),
               key=lambda p: int(p[4:]))        # every scenario in prompts.txt, in number order
_unfilled = [f"{p}.{w}" for p in PARTS for w in ("full", "partial", "vague")
             if not PROMPTS.get(f"{p}.{w}") or PROMPTS[f"{p}.{w}"].startswith("<")]
assert not _unfilled, f"write these prompts first: {_unfilled}"

if "ANTHROPIC_API_KEY" not in os.environ:
    _env = pathlib.Path.home() / ".config/mech_llm.env"
    _lines = _env.read_text().splitlines() if _env.exists() else []
    _found = [x.split("=", 1)[1].strip(" '\"") for x in _lines if "ANTHROPIC_API_KEY=" in x]
    os.environ["ANTHROPIC_API_KEY"] = _found[0] if _found else getpass.getpass("ANTHROPIC_API_KEY: ")


def _code_version():
    """The commit, marked when tracked files differ from it (notebooks do not count: running one changes it)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()

    changed = git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)experiments/*.ipynb")
    return git("rev-parse", "--short", "HEAD") + (" +uncommitted" if changed else "")


def _finished(folder, args):
    """True when the run has written its result."""
    if "--intake-only" in args:
        return (folder / "intake.json").exists()
    if "--plan-only" in args:
        return (folder / "plan.json").exists()
    try:
        return bool(json.loads((folder / "session.json").read_text())["end_reason"])
    except (OSError, ValueError, KeyError):
        return False


def _asked_fields(folder):
    """The fields of the --active questions, or None while nothing has been asked. The planner writes this file just
    before it asks."""
    try:
        return json.loads((folder / "answers.fields.json").read_text())
    except (OSError, ValueError):
        return None


def _reply(fields, folder, case):
    """The one line that answers the --active questions."""
    if AUTO_ANSWER:
        given = [(i, T.answer(TRUTH, case.split(".")[0], field)) for i, field in enumerate(fields, 1)]
        reply = "; ".join(f"{i}. {text}" for i, text in given if text)
    else:
        console = folder / "console.txt"
        while "leave blank to accept" not in console.read_text():
            time.sleep(0.2)
        print(console.read_text())
        reply = input("your answer (blank keeps the assumed values): ")
    reply = " ".join(reply.split())
    if reply.lower() in ("q", "stop"):          # these would stop the run
        reply = ""
    print(f"   -> {reply or '(keep the assumed values)'}")
    return reply


def _start(name):
    """The new, empty folder of a run, or None when the run is already finished."""
    folder = REPO / OUT / name
    if (folder / "done").exists() and not REDO:
        print(f"have    {name}")
        return None
    if folder.exists():                     # an earlier try: keep it, out of the results
        old = REPO / OUT / "old" / f"{name}.{time.time_ns()}"
        old.parent.mkdir(parents=True, exist_ok=True)
        folder.rename(old)
    folder.mkdir(parents=True)
    (folder / "commit.txt").write_text(_code_version())
    return folder


def run(name, case, flags=""):
    """One run_campaign.py call. name: folder under runs/experiment_v3_1. case: a name in prompts.txt, or the request
    itself. flags: everything else, as you would type it in a terminal."""
    if case not in PROMPTS and re.fullmatch(r"test\d+\.\w+", case):
        raise KeyError(f"no prompt named {case}")
    folder = _start(name)
    if folder is None:
        return
    args = shlex.split(flags)
    if "--active" in args:
        args += ["--answers", str(folder / "answers.json")]
    command = [PY, "run_campaign.py", PROMPTS.get(case, case), "--workdir", str(folder), "--yes", *args]
    print(f"run     {name}   [{case}]  {flags}")
    _execute(name, folder, command, args, case)


def second_round(part, repeat=1, flags=""):
    """O2b: a second round planned from feedback on the first 3 designs of the part's one-round run
    (round2_from.py). flags: the spending cap."""
    source = REPO / OUT / "o2b_one_round" / f"{part}.r{repeat}"
    name = f"o2b_feedback/{part}.r{repeat}"
    if not (source / "done").exists():
        print(f"skip    {name}   its one-round run is not finished")
        return
    folder = _start(name)
    if folder is None:
        return
    args = shlex.split(flags)
    command = [PY, "experiments/round2_from.py", "--source", str(source), "--workdir", str(folder), *args]
    print(f"run     {name}   {flags}")
    _execute(name, folder, command, args, f"{part}.full")


def _execute(name, folder, command, args, case):
    """Start a run's process, wait for it, and mark it done."""
    start, saved_at, answered = time.time(), None, "--active" not in args
    with open(folder / "errors.txt", "w") as errors:        # normal output goes to console.txt in the same folder
        process = subprocess.Popen(command, cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                   stderr=errors, text=True, start_new_session=True,
                                   env={**os.environ, "MPLBACKEND": "Agg"})
    try:
        while process.poll() is None:
            if not answered:
                fields = _asked_fields(folder)
                if fields is not None:
                    process.stdin.write(_reply(fields, folder, case) + "\n")
                    process.stdin.flush()
                    answered = True
            if _finished(folder, args):
                saved_at = saved_at or time.time()
                if time.time() - saved_at > 20:
                    print("        the result is saved but the run did not exit, so it is stopped")
                    break
            time.sleep(0.5)
    finally:
        if process.poll() is None:          # did not exit, or you interrupted the cell
            os.killpg(process.pid, signal.SIGKILL)

    seconds = int(time.time() - start)
    ok = _finished(folder, args)
    if ok:
        (folder / "done").write_text(str(seconds))
    for pattern in ("mesh.msh", "job.inp", "*.npz"):        # about 80 MB per solve
        for file in folder.rglob(pattern):
            file.unlink()
    print(f"{'ok    ' if ok else 'FAILED'}  {name}  {seconds / 60:.1f} min"
          + ("" if ok else f"   see {OUT}/{name}/errors.txt and console.txt"))


def report(section, *extra):
    """Run analysis_v3.py for one section and show its tables and plots."""
    done = subprocess.run([PY, "experiments/analysis_v3.py", section, *extra], cwd=REPO, capture_output=True, text=True)
    plots = []
    for line in done.stdout.splitlines():
        if line.startswith("PLOT "):
            plots.append(line[5:])
        else:
            print(line)
    if done.returncode:
        print(done.stderr)
    from IPython.display import Image, display
    for path in plots:
        display(Image(filename=path))
