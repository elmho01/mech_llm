"""Plumbing for run_experiments_v2.ipynb. The notebook says what to run; this does it.

    run(name, case, flags)    is:    run_campaign.py "<request of case>" --workdir runs/experiment_v2/<name> --yes <flags>
    report(section)           runs analysis_v2.py and shows its plots

run() also answers the --active questions from the true values, skips runs that are already finished, and notes
which commit each run was made with.
"""
import getpass
import json
import os
import pathlib
import re
import runpy
import shlex
import signal
import subprocess
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
PY = str(REPO / "cad-env/bin/python")
OUT = "runs/experiment_v2"                  # relative to the repository
ANSWERS = REPO.parent / "answers"           # test prompts and true values, outside the repository on purpose

REDO = False            # False: a finished run is left alone. True: it moves to runs/experiment_v2/old/ and runs again
AUTO_ANSWER = True      # False: --active questions wait for you in live_view.py


def _load_prompts():
    """{case name: request text} from ../answers/prompts.txt."""
    prompts = {}
    for block in (ANSWERS / "prompts.txt").read_text().split("=== ")[1:]:
        name, text = block.split(" ===", 1)
        prompts[name] = text.strip()
    return prompts


PROMPTS = _load_prompts()
PARTS = sorted(name.split(".")[0] for name in PROMPTS if name.endswith(".full"))[:5]     # test1 to test5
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


def _reply(question, folder, case):
    """The one-line reply to a waiting question, or None when you are to answer it in live_view.py."""
    print(question.strip())
    numbered = [line for line in question.splitlines() if line.split(". ")[0].isdigit()]
    if not numbered:                        # not an --active question: approving a material that is not listed
        print("   -> n  (not one of the planned questions)")
        return "n"
    if not AUTO_ANSWER:
        print("   waiting for your answer in live_view.py")
        return None
    answer = runpy.run_path(str(REPO / "experiments/results.py"))["answer"]
    fields = json.loads((folder / "answers.fields.json").read_text())        # which value each question is about
    given = [(i, answer(case.split(".")[0], field)) for i, field in enumerate(fields, 1)]
    reply = "; ".join(f"{i}. {text}" for i, text in given if text)
    print(f"   -> {reply or '(keep the assumed values)'}")
    return reply


def run(name, case, flags=""):
    """One run_campaign.py call. name: folder under runs/experiment_v2. case: a name in prompts.txt, or the request
    itself. flags: everything else, as you would type it in a terminal."""
    folder = REPO / OUT / name
    if (folder / "done").exists() and not REDO:
        print(f"have    {name}")
        return
    if case not in PROMPTS and re.fullmatch(r"test\d+\.\w+", case):
        raise KeyError(f"no prompt named {case}")
    if folder.exists():                     # an earlier try: keep it, out of the results
        old = REPO / OUT / "old" / f"{name}.{time.time_ns()}"
        old.parent.mkdir(parents=True, exist_ok=True)
        folder.rename(old)
    folder.mkdir(parents=True)
    (folder / "commit.txt").write_text(_code_version())

    args = shlex.split(flags)
    if "--active" in args:
        args += ["--answers", str(folder / "answers.json")]
    command = [PY, "run_campaign.py", PROMPTS.get(case, case), "--workdir", str(folder), "--yes", *args]
    print(f"run     {name}   [{case}]  {flags}")

    start, asked, saved_at = time.time(), None, None
    with open(folder / "errors.txt", "w") as errors:        # normal output goes to console.txt in the same folder
        process = subprocess.Popen(command, cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                   stderr=errors, text=True, start_new_session=True,
                                   env={**os.environ, "MPLBACKEND": "Agg"})
    try:
        while process.poll() is None:
            try:                            # a waiting question is in prompt.json
                q = json.loads((folder / "prompt.json").read_text())
            except (OSError, ValueError):
                q = {}
            if q.get("asked", asked) != asked:
                asked = q["asked"]
                reply = _reply(q["question"], folder, case)
                if reply is not None:
                    process.stdin.write(reply + "\n")
                    process.stdin.flush()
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
    """Run analysis_v2.py for one section and show its tables and plots."""
    done = subprocess.run([PY, "experiments/analysis_v2.py", section, *extra], cwd=REPO, capture_output=True, text=True)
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
