"""The three stages of a design as plain blocking functions, for the AuCaM workflows of step 7.

    rec = design_stage(job, settings, workdir)                                  # Builder + CAD gate (run_design)
    rec = setup_stage(job, settings, workdir, rec.try_dir)                      # setup agent picks the faces (run_setup, no solve)
    rec = solve_stage(job, settings, workdir, rec.try_dir, set.choice,          # mesh, input deck, solver, metrics (run_simulation)
                      setup_dir=set.setup_dir, view_path=set.view_path, setup_warnings=set.warnings)

Each call is one launch: it never raises, writes <workdir>/<design_id>/stages/NN_<stage>.json and returns a
StageRecord. pipeline.run_job is not used and not changed; these functions call the same run_design, run_setup
and run_simulation, with the same folder layout (<workdir>/<design_id>/tryN/..., tryN/setup/, tryN/setup/attempt1/),
so a design made here can be read by run_job(start_at="setup") and the other way round.

Setup and solve are separate launches so that the controller sees the face choice before any solve, can act on
a failed solve without repeating the setup model call (a re-solve at another fidelity or node limit), and, later,
can hold a review window between the two.

What the controller gets that run_job's ResultRecord does not carry: the fidelity used, spend and model tokens
of this launch alone (ledger rows are tagged with stage and launch_id), a geometry summary of the design, the
chosen interface faces with their extents, mesh statistics, and the signals (geometry_fault, fixable_by_setup).

Hints. A rerun is a new launch with a hint text (design_hint, length_hint, retry_prompt, setup_hint). The design
hint goes to run_design as parent_context. The setup hint goes to run_setup only if its signature has a `hint`
parameter (setup_agent.py has it in this patch); otherwise signals["hint_delivered"] is False.
"""
import inspect, json, pathlib, time, traceback, uuid

import ledger
from faces import describe_faces
from pipeline import PREVIOUS, fresh, geometry_fault, retry_prompt, stop_reason, try_dirs
from repair_loop import run_design
from schemas import Cost, JobSpec, ResultRecord, result_from_records
from setup_agent import fixable_by_setup, run_setup
from sim_job import hole_diameter_mm, run_simulation
from stage_schemas import RunSettings, StageRecord

MESH_KEYS = ("n_nodes", "n_tets", "shortest_edge_mm", "shortest_edge_at_mm", "size_max_mm", "sicn_min",
             "n_inverted", "volume_err", "mesh_s", "fidelity")


# ---------------- hints for a rerun ----------------
def design_hint(script, why):
    """For a design that did not produce a valid solid."""
    return ("Here is your previous design:\n```python\n" + script + "\n```\n"
            "It did not produce a valid solid: " + str(why)[:800] + "\n"
            "Fix the script. Return the complete corrected script in a single python code block, "
            "following the original rules.")


def length_hint():
    """For a Builder reply that was cut off at the context limit (there is no script to show)."""
    return ("Your previous reply was cut off before the script was complete. Write a shorter, simpler "
            "script. Return the complete script in a single python code block, following the original rules.")


def setup_hint(why):
    """For a setup answer that was rejected or whose simulation failed."""
    return ("Your previous answer did not work: " + str(why)[:800] + "\n"
            "Choose again. If your faces are certainly right, repeat them.")


# ---------------- small helpers ----------------
def cache_path(step):
    """Where the face table of a STEP file is kept: attempt1.step -> attempt1.faces.json."""
    return pathlib.Path(step).with_suffix(".faces.json")


def read_faces(step):
    p = cache_path(step)
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except ValueError:
        return None


def cached_faces(step, fallback=describe_faces):
    """A list_faces function for run_setup: the table the design stage saved, else the real lister."""
    faces = read_faces(step)
    return {"ok": True, "faces": faces} if faces is not None else fallback(step)


def launch_spend(launch_id):
    """(Cost, {prompt, completion}, model calls) of one launch, from its tagged ledger rows."""
    rows = []
    for k in range(4):          # a row being written while we read can be cut off: read again
        try:
            rows = ledger.rows(launch_id=launch_id)
            break
        except ValueError:
            time.sleep(0.05 * (k + 1))
    llm_rows = [r for r in rows if r["kind"] == "llm"]
    tokens = {"prompt": sum(r.get("input_tokens", 0) for r in llm_rows),
              "completion": sum(r.get("output_tokens", 0) for r in llm_rows)}
    return Cost(**ledger.total(rows)), tokens, len(llm_rows)


def next_record_path(d, stage):
    sd = pathlib.Path(d) / "stages"
    sd.mkdir(parents=True, exist_ok=True)
    return sd / f"{len(list(sd.glob('*.json'))) + 1:02d}_{stage}.json"


def write_record(path, job, stage, launch_id, launch_no, settings, hint, t0, seconds, status, reason=None,
                 error=None, result=None, **extra):
    """Build the StageRecord of a launch from its ledger rows, save it to path and return it."""
    t1 = time.time()
    spend, tokens, n_llm = launch_spend(launch_id)
    rec = StageRecord(
        design_id=job.design_id, stage=stage, launch_id=launch_id, launch_no=launch_no, status=status,
        reason=reason, error=None if error is None else str(error)[-1500:], settings=settings,
        hint_given=hint is not None, started_at=t0, ended_at=t1,
        seconds={k: round(v, 2) for k, v in seconds.items()}, spend=spend, tokens=tokens, llm_calls=n_llm,
        record_path=str(path), result=None if result is None else result.model_dump(), **extra)
    path.write_text(rec.model_dump_json(indent=2))
    return rec


def load_design(job, try_dir):
    """(try folder, design record, script path, STEP path) of the valid design saved in try_dir."""
    tdir = pathlib.Path(try_dir)
    rec = json.loads((tdir / job.design_id / "record.json").read_text())
    if rec["status"] != "success":
        raise ValueError(f"no valid design in {tdir}")
    script = rec["script_path"]
    return tdir, rec, script, script.removesuffix(".py") + ".step"


def interface_summary(choice, step):
    """The chosen support and load faces with type, extent and area, from the face table saved with the design."""
    faces = {f["face"]: f for f in read_faces(step) or []}
    picked = choice or {}
    return {role: [{"face": n, "type": faces[n]["type"], "extent_mm": faces[n]["extent_mm"],
                    "area_mm2": faces[n]["area_mm2"]}
                   for n in picked.get(f"{role}_faces", []) if n in faces]
            for role in ("support", "load")}


def cancelled_result(job, stage, why, design_rec=None):
    """The same cancelled ResultRecord run_job writes: stage is the one that did not start."""
    rec = design_rec or {}
    ok = rec.get("status") == "success"
    return ResultRecord(
        design_id=job.design_id, round=job.round, status="cancelled", stage=stage,
        error=f"cancelled before {stage}: {why}"[:1500], reason="cancelled", resume_at=PREVIOUS[stage],
        attempts=len(rec.get("attempts", [])),
        step_path=rec["script_path"].removesuffix(".py") + ".step" if ok else None)


def finalize_result(job, base, records):
    """Add what run_job adds to its record: designs made, seconds per stage, ledger cost of the design_id.
    base: the ResultRecord of the stage that ended the design; records: every StageRecord of it, oldest first.
    The total is the sum of the stage seconds: it leaves out the time a launch waited in the queue."""
    secs = {"design": 0.0, "setup": 0.0, "simulate": 0.0}
    for r in records:
        for k, v in r.seconds.items():
            secs[k] = secs.get(k, 0.0) + v
    secs["total"] = secs["design"] + secs["setup"] + secs["simulate"]
    return base.model_copy(update={
        "job_attempts": sum(1 for r in records if r.stage == "design" and r.status != "cancelled"),
        "seconds": {k: round(v, 2) for k, v in secs.items()},
        "cost": Cost(**ledger.totals(design_id=job.design_id))})


def geometry_summary(rec, step, list_faces):
    """Bounding box, volume and holes of a valid design. Saves the face table next to the STEP file so the
    setup stage does not list the faces again. A failed face lister is reported here and left to the setup
    stage, which fails with reason "faces" as in run_job."""
    res = rec["result"]
    g = {"bbox_mm": res.get("bbox_mm"), "volume_mm3": res.get("volume_mm3")}
    t0 = time.perf_counter()
    table = list_faces(step)
    ledger.record_tool("faces", time.perf_counter() - t0, ok=table["ok"])
    if not table["ok"]:
        g["faces_error"] = str(table["error"])[-300:]
        return g
    faces = table["faces"]
    cache_path(step).write_text(json.dumps(faces))
    cyl = [f for f in faces if f["type"] == "Cylinder"]
    g.update(n_faces=len(faces), n_cylinders=len(cyl),
             holes=[{"face": f["face"], "diameter_mm": round(hole_diameter_mm(f), 2),
                     "length_mm": max(f["extent_mm"]), "center_mm": f["center_mm"]} for f in cyl])
    return g


# ---------------- design ----------------
def design_stage(job: JobSpec, settings: RunSettings, workdir, *, hint=None, launch_no=1, cancel=None,
                 run_id=None, run=run_design, list_faces=describe_faces) -> StageRecord:
    """One design launch: settings.design_attempts Builder attempts, then the CAD gate result.
    hint: text appended to the Builder prompt (a rerun). cancel: see pipeline.stop_reason; checked once, before
    the Builder is called. run, list_faces: replaceable for tests."""
    launch_id = uuid.uuid4().hex[:8]
    t0 = time.time()
    d = pathlib.Path(workdir) / job.design_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "job.json").write_text(job.model_dump_json(indent=2))
    path = next_record_path(d, "design")

    def finish(status, reason=None, error=None, result=None, **extra):
        return write_record(path, job, "design", launch_id, launch_no, settings, hint, t0,
                            {"design": time.time() - t0}, status, reason, error, result, **extra)

    with ledger.tags(design_id=job.design_id, round=job.round, stage="design", launch_id=launch_id, run_id=run_id):
        try:
            why = stop_reason(cancel)
            if why:
                return finish("cancelled", "cancelled", f"cancelled before design: {why}",
                              result=cancelled_result(job, "design", why))
            folder = d / f"try{len(try_dirs(d)) + 1}"
            rec = run(job.builder_prompt(), max_attempts=settings.design_attempts, workdir=str(folder),
                      temperature=settings.design_temperature, parent_context=hint,
                      seed=job.seed if settings.seed is None else settings.seed,
                      design_id=job.design_id, profile=settings.profile)
            attempts = rec.get("attempts", [])
            info = dict(try_dir=str(folder), script_sha=attempts[-1].get("script_sha") if attempts else None)
            if rec["status"] != "success":
                res = result_from_records(job, rec)
                last = folder / job.design_id / f"attempt{len(attempts)}.py"
                return finish("failed", res.reason, res.error, result=res,
                              script_path=str(last) if attempts and last.exists() else None, **info)
            step = rec["script_path"].removesuffix(".py") + ".step"
            return finish("success", script_path=rec["script_path"], step_path=step,
                          geometry=geometry_summary(rec, step, list_faces), **info)
        except Exception:
            tb = traceback.format_exc()
            res = ResultRecord(design_id=job.design_id, round=job.round, status="failed", stage="design",
                               reason="exception", error=tb[-1500:])
            return finish("failed", "exception", tb, result=res)


# ---------------- setup: the setup agent picks the faces ----------------
def setup_stage(job: JobSpec, settings: RunSettings, workdir, try_dir, *, hint=None, launch_no=1, cancel=None,
                run_id=None, setup=run_setup, list_faces=describe_faces) -> StageRecord:
    """One setup launch on the design saved in try_dir: the setup agent answers (settings.setup_attempts
    answers; 1 means no double-check and no in-stage repair) and the code check accepts or rejects the choice.
    Nothing is meshed or solved: a success carries the choice, the chosen faces with their extents, the picture
    path and the agent's doubts as warnings, and no result record. A failure carries the result record, with
    run_job's reasons (faces, interface_missing, invalid_choice, llm_error).
    cancel is checked once, before the setup agent is called. setup, list_faces: replaceable for tests."""
    launch_id = uuid.uuid4().hex[:8]
    t0 = time.time()
    d = pathlib.Path(workdir) / job.design_id
    d.mkdir(parents=True, exist_ok=True)
    path = next_record_path(d, "setup")

    def finish(status, reason=None, error=None, result=None, **extra):
        return write_record(path, job, "setup", launch_id, launch_no, settings, hint, t0,
                            {"setup": time.time() - t0}, status, reason, error, result, **extra)

    with ledger.tags(design_id=job.design_id, round=job.round, stage="setup", launch_id=launch_id, run_id=run_id):
        try:
            tdir, design_rec, script, step = load_design(job, try_dir)
            why = stop_reason(cancel)
            if why:
                return finish("cancelled", "cancelled", f"cancelled before setup: {why}",
                              result=cancelled_result(job, "setup", why, design_rec), try_dir=str(tdir))
            extra, delivered = {}, hint is None
            if hint is not None and "hint" in inspect.signature(setup).parameters:
                extra["hint"], delivered = hint, True
            sdir = fresh(tdir / "setup")
            out = setup(job, step, design_rec["result"]["volume_mm3"], workdir=sdir,
                        max_attempts=settings.setup_attempts, profile=settings.profile,
                        temperature=settings.setup_temperature, seed=settings.seed, solve=False,
                        use_schema=settings.use_schema, timeout_s=settings.timeout_s, view=settings.view,
                        list_faces=lambda s: cached_faces(s, list_faces), **extra)
            common = dict(try_dir=str(tdir), script_path=script, step_path=step, setup_dir=str(sdir),
                          view_path=out["view_path"], choice=out.get("choice"),
                          interface_faces=interface_summary(out.get("choice"), step),
                          warnings=list(out["warnings"]),
                          signals={"geometry_fault": geometry_fault(out), "hint_delivered": delivered})
            if out["status"] == "success":
                return finish("success", **common)
            res = result_from_records(job, design_rec, out["sim"], view_path=out["view_path"], reason=out["reason"])
            return finish("failed", res.reason, res.error, result=res, **common)
        except Exception:
            tb = traceback.format_exc()
            res = ResultRecord(design_id=job.design_id, round=job.round, status="failed", stage="setup",
                               reason="exception", error=tb[-1500:])
            return finish("failed", "exception", tb, result=res)


# ---------------- solve: mesh, input deck, solver, metrics ----------------
def solve_stage(job: JobSpec, settings: RunSettings, workdir, try_dir, choice, *, setup_dir=None, view_path=None,
                setup_warnings=(), hint=None, launch_no=1, cancel=None, run_id=None,
                simulate=run_simulation) -> StageRecord:
    """One solve launch on the design saved in try_dir with the given face choice ({support_faces, load_faces}):
    mesh at settings.fidelity under settings.max_nodes, input deck, CalculiX, checks and metrics. No model call.
    setup_dir, view_path and setup_warnings come from the setup record: the solver files go to
    <setup_dir>/attempt1 (attempt1_2 and so on for a re-solve), the picture path and the setup agent's doubts
    are carried into the result record as run_setup does. The record always carries a result.
    cancel is checked once, before the solve. simulate: replaceable for tests."""
    launch_id = uuid.uuid4().hex[:8]
    t0 = time.time()
    d = pathlib.Path(workdir) / job.design_id
    d.mkdir(parents=True, exist_ok=True)
    path = next_record_path(d, "solve")
    secs = {"simulate": 0.0}

    def finish(status, reason=None, error=None, result=None, **extra):
        return write_record(path, job, "solve", launch_id, launch_no, settings, hint, t0, secs, status, reason,
                            error, result, **extra)

    with ledger.tags(design_id=job.design_id, round=job.round, stage="solve", launch_id=launch_id, run_id=run_id):
        try:
            tdir, design_rec, script, step = load_design(job, try_dir)
            common = dict(try_dir=str(tdir), script_path=script, step_path=step, setup_dir=setup_dir,
                          view_path=view_path, choice=choice, interface_faces=interface_summary(choice, step),
                          fidelity=settings.fidelity)
            why = stop_reason(cancel)
            if why:
                return finish("cancelled", "cancelled", f"cancelled before simulate: {why}",
                              result=cancelled_result(job, "simulate", why, design_rec), **common)
            sdir = fresh(pathlib.Path(setup_dir or tdir / "setup") / "attempt1")
            t = time.perf_counter()
            more = {} if settings.solver_threads == 1 else {"solver_threads": settings.solver_threads}
            if settings.solve_device == "cpu":
                more["device"] = "cpu"
            try:
                sim = simulate(step, design_rec["result"]["volume_mm3"], choice["support_faces"],
                               choice["load_faces"], job.requirements.load, job.requirements.material,
                               support_dofs=tuple(job.support_dofs), fidelity=settings.fidelity, workdir=sdir,
                               timeout_s=settings.timeout_s, max_nodes=settings.max_nodes, **more)
            finally:
                secs["simulate"] += time.perf_counter() - t
            sim = {**sim, "warnings": list(sim.get("warnings", [])) + list(setup_warnings)}
            ok = sim["status"] == "success"
            res = result_from_records(job, design_rec, sim, view_path=view_path,
                                      reason=None if ok else "simulation")
            as_setup_saw_it = {"status": sim["status"], "reason": None if ok else "simulation",
                               "stage": sim.get("stage") or "simulate", "error": str(sim.get("error"))}
            signals = {"geometry_fault": geometry_fault(as_setup_saw_it),
                       "fixable_by_setup": (not ok) and fixable_by_setup(sim)}
            return finish("success" if ok else "failed", res.reason, res.error, result=res,
                          warnings=list(res.warnings), signals=signals,
                          mesh={k: sim["mesh"][k] for k in MESH_KEYS if k in (sim.get("mesh") or {})}, **common)
        except Exception:
            tb = traceback.format_exc()
            res = ResultRecord(design_id=job.design_id, round=job.round, status="failed", stage="simulate",
                               reason="exception", error=tb[-1500:])
            return finish("failed", "exception", tb, result=res)
