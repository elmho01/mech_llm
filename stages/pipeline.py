"""One job spec in, one result record out.

    from stages.pipeline import run_job
    record = run_job(job)                              # a schemas.ResultRecord, never an exception
    record = run_job(job, cancel=event)                # event.set() stops the job before its next stage
    record = run_job(job, start_at=record.resume_at)   # go back one stage after a cancel

Stages, in order:  design (Builder + CAD repair loop)  ->  setup (setup agent picks faces)
->  simulate (mesh, solve; repeated if the setup agent is asked to choose again)  ->  record.

Cancel checks happen before design, before setup and before every simulate attempt. A stage that
is already running is not interrupted, so a cancel waits for at most one Builder attempt, one
setup answer or one mesh-and-solve. A cancelled record names the stage that did not start, and
resume_at names the stage before it: the stage whose result the caller may want to redo.

Retry: when the setup stage fails for a reason a new design could cure (no face for a required
interface, the face list failed, the mesh failed), the failure is sent back to the Builder with
the previous script, like the CAD repair loop does, and the job runs again from design. At most
job_attempts designs are made.

Every outcome is a ResultRecord with status success, failed or cancelled. An exception anywhere
becomes a failed record with reason "exception". (Ctrl-C is not caught: it stops the program.)
Cost is what this call of run_job used (meter.py).

Files go to <workdir>/<design_id>/: job.json, result.json, and one tryN/ folder per design with
tryN/<design_id>/ (attemptK.py/.step, record.json) and tryN/setup/ (setup_record.json, view.png,
solver files; a setup redone on the same design is setup_2, setup_3, ...).
"""
import json
import pathlib
import time
import traceback

from core import meter
from core import prompt_files
from core import run_paths
from agents.repair_loop import run_design
from core.schemas import Cost, JobSpec, ResultRecord, result_from_records
from agents.setup_agent import run_setup
from stages.sim_job import run_simulation

# The stage before each stage, for resume_at.
PREVIOUS = {"design": "design", "setup": "design", "simulate": "setup"}


def stop_reason(cancel):
    """None to carry on, otherwise a short reason. cancel is None, an Event (anything with
    is_set()), or a function that returns a falsy value, True, or a reason string."""
    if cancel is None:
        return None
    if hasattr(cancel, "is_set"):
        return "cancelled" if cancel.is_set() else None
    why = cancel()
    return None if not why else (why if isinstance(why, str) else "cancelled")


def geometry_fault(out):
    """Could a different design cure this setup failure? A face that is missing, a face list
    that failed and a mesh that failed belong to the geometry. A confused setup agent, a model
    error and a timeout do not."""
    if out["status"] == "success":
        return False
    if out["reason"] in ("interface_missing", "faces"):
        return True
    return out["reason"] == "simulation" and out["stage"] == "mesh" and "timeout" not in str(out["error"])


def retry_prompt(script, why):
    """For a valid design the analysis could not be set up on (prompts/builder.md)."""
    return prompt_files.fill(prompt_files.get("builder", "rerun_setup_impossible"), script=script, why=str(why)[:800])


def fresh(path):
    """path, or path_2, path_3, ... whichever does not exist yet."""
    path = pathlib.Path(path)
    out, k = path, 1
    while out.exists():
        k += 1
        out = path.with_name(f"{path.name}_{k}")
    return out


def try_dirs(d):
    """The job's tryN folders, oldest first."""
    return sorted((p for p in pathlib.Path(d).glob("try*") if p.name[3:].isdigit()),
                  key=lambda p: int(p.name[3:]))


def latest_design(d, design_id):
    """(folder, design record) of the newest successful design saved for this job, else (None, None)."""
    for t in reversed(try_dirs(d)):
        f = t / design_id / "record.json"
        if f.exists():
            rec = json.loads(f.read_text())
            if rec["status"] == "success":
                return t, rec
    return None, None


def run_job(job: JobSpec, workdir=None, cancel=None, profile=None, setup_attempts=3,
            job_attempts=2, start_at="design", view=None, parent_context=None, sim_timeout_s=300) -> ResultRecord:
    """Run one design from its job spec to a result record.

    job: a validated JobSpec. attempt_budget is the number of Builder attempts per design;
        fidelity, support_dofs, seed and every requirement come from it.
    cancel: see stop_reason().
    profile: model placement (hybrid, all_cloud, all_local); default as in llm.py.
    setup_attempts: the setup agent's answers, repairs included (setup_agent.run_setup).
    job_attempts: designs made by this call, retries included. 1 turns the retry off.
    start_at: "design", or "setup" to reuse the newest saved design of this job (give the same
        workdir, and run from the same folder, since saved paths are relative). A cancelled
        record's resume_at says which to use.
    workdir: default a new timestamped folder, runs/jobs/<MMDD_HHMMSS>. A start_at="setup" run has no
        folder to find in a new one, so it must be given the workdir of the first run.
    view: draw the part and face choices to setup/view.png. Default follows MECH_LLM_VIEWS=1.
        The path is carried into the record as view_path.
    parent_context: text appended to the Builder prompt, to vary an earlier design.
    """
    t_start = time.perf_counter()
    if workdir is None:
        if start_at != "design":
            raise ValueError(f"start_at={start_at!r} reuses a saved design, so give the workdir of the first run")
        workdir = run_paths.new_dir("jobs")
    d = pathlib.Path(workdir) / job.design_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "job.json").write_text(job.model_dump_json(indent=2))
    secs = {"design": 0.0, "setup": 0.0, "simulate": 0.0}
    state = {"stage": "design", "design": None, "cancelled": None, "tries": 0}

    def cancelled(stage, why):
        rec = state["design"] or {}
        ok = rec.get("status") == "success"
        return ResultRecord(
            design_id=job.design_id, round=job.round, status="cancelled", stage=stage,
            error=f"cancelled before {stage}: {why}"[:1500], reason="cancelled",
            resume_at=PREVIOUS[stage], attempts=len(rec.get("attempts", [])),
            step_path=rec["script_path"].removesuffix(".py") + ".step" if ok else None)

    def failed(stage, reason, error):
        return ResultRecord(design_id=job.design_id, round=job.round, status="failed",
                            stage=stage, reason=reason, error=error[-1500:])

    def guarded(*args, **kw):          # run_setup calls this before every mesh and solve
        w = stop_reason(cancel)
        if w:
            state["cancelled"] = w
            return {"status": "failed", "stage": "cancelled", "error": w, "solver_status": "not_run",
                    "inputs": {"support_faces": list(args[2]), "load_faces": list(args[3])},
                    "warnings": [], "metrics": {}}
        state["stage"] = "simulate"
        t0 = time.perf_counter()
        try:
            return run_simulation(*args, **kw)
        finally:
            secs["simulate"] += time.perf_counter() - t0

    def stages():
        context, design, folder = parent_context, None, None
        if start_at == "setup":
            folder, design = latest_design(d, job.design_id)
            if design is None:
                return failed("setup", "no_design",
                              "start_at='setup' but no successful design is saved for this job")
            state["design"], state["tries"] = design, 1
        elif start_at != "design":
            raise ValueError(f"start_at must be 'design' or 'setup', not {start_at!r}")

        while True:
            if design is None:
                state["stage"] = "design"
                why = stop_reason(cancel)
                if why:
                    return cancelled("design", why)
                folder = d / f"try{len(try_dirs(d)) + 1}"
                state["tries"] += 1
                t0 = time.perf_counter()
                try:
                    design = state["design"] = run_design(
                        job.builder_prompt(), max_attempts=job.attempt_budget, workdir=str(folder),
                        parent_context=context, seed=job.seed, design_id=job.design_id, profile=profile)
                finally:
                    secs["design"] += time.perf_counter() - t0
                if design["status"] != "success":
                    return result_from_records(job, design)

            state["stage"] = "setup"
            why = stop_reason(cancel)
            if why:
                return cancelled("setup", why)
            script = design["script_path"]
            sim_before, t0 = secs["simulate"], time.perf_counter()
            try:
                out = run_setup(job, script.removesuffix(".py") + ".step", design["result"]["volume_mm3"],
                                workdir=fresh(folder / "setup"), max_attempts=setup_attempts, profile=profile,
                                view=view, timeout_s=sim_timeout_s, simulate=guarded)
            finally:
                secs["setup"] += time.perf_counter() - t0 - (secs["simulate"] - sim_before)
            if state["cancelled"]:
                return cancelled("simulate", state["cancelled"])
            if geometry_fault(out) and state["tries"] < job_attempts:
                context = retry_prompt(pathlib.Path(script).read_text(), out["error"])
                design = None
                continue
            state["stage"] = "record"
            return result_from_records(job, design, out["sim"], view_path=out["view_path"],
                                       reason=None if out["status"] == "success" else out["reason"])

    spent = meter.Meter()
    token = meter.CURRENT.set(spent)
    try:
        try:
            record = stages()
        except Exception:
            record = failed(state["stage"], "exception", traceback.format_exc())
    finally:
        meter.CURRENT.reset(token)
    used = spent.totals()
    secs["total"] = time.perf_counter() - t_start
    record = record.model_copy(update={
        "job_attempts": state["tries"], "seconds": {k: round(v, 2) for k, v in secs.items()},
        "cost": Cost(cpu_core_s=used["cpu_s"], **{k: used[k] for k in ("cloud_tokens", "local_tokens", "gpu_s", "usd")})})
    (d / "result.json").write_text(record.model_dump_json(indent=2))
    return record
