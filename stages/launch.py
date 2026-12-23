"""The three stages of a design as plain blocking functions, one AuCaM workflow each.

    rec = design_stage(job, settings, workdir)                              # Builder + CAD gate
    rec = setup_stage(job, settings, workdir, rec.try_dir)                  # the setup agent picks the faces
    sol = solve_stage(job, settings, workdir, rec.try_dir, set.choice,      # mesh, input deck, solver, metrics
                      setup_dir=set.setup_dir, view_path=set.view_path, setup_warnings=set.warnings)

Each call is one launch: it never raises, writes <workdir>/<design_id>/stages/NN_<stage>.json and returns a
StageRecord. They call the same run_design, run_setup and run_simulation as pipeline.run_job, with the same folder
layout (<workdir>/<design_id>/tryN/..., tryN/setup/, tryN/setup/attempt1/), so a design made here can be read by
run_job(start_at="setup") and the other way round.

Setup and solve are separate launches so that the controller sees the face choice before any solve, and can act
on a failed solve without repeating the setup model call (a re-solve at another fidelity or node limit).

What a StageRecord carries that run_job's ResultRecord does not: the fidelity used, the spend and model tokens of
this launch alone (its own thread's CPU time and its model calls; AuCaM charges the claimed cores), a geometry
summary of the design, the chosen
interface faces with their extents, mesh statistics, and the signals (geometry_fault, fixable_by_setup).

Hints. A rerun is a new launch with a hint text (design_hint, length_hint, pipeline.retry_prompt, setup_hint; the
wording is in prompts/builder.md and prompts/setup.md). The
design hint goes to run_design as parent_context; the setup hint goes to run_setup.
"""
import json
import pathlib
import time
import traceback
import uuid

from agents import cad_check
from campaign import calls
from core import meter
from core import prompt_files
from core import runlog
from core import stopper
from agents.cad_review import review_design
from stages.tools import describe_faces
from stages.pipeline import PREVIOUS, fresh, geometry_fault, stop_reason, try_dirs
from agents.repair_loop import run_design
from core.schemas import Cost, JobSpec, Metrics, ResultRecord, result_from_records
from agents.setup_agent import MESH_NUMBERS, fixable_by_setup, run_checked_setup, run_setup
from stages.sim_job import MATERIALS, hole_diameter_mm, run_simulation, solve_prepared
from stages.stage_schemas import RunSettings, StageRecord

RERUN_NO_SOLID = prompt_files.get("builder", "rerun_no_solid")
RERUN_OVER_MASS = prompt_files.get("builder", "rerun_over_mass")
RERUN_OUT_OF_BOUNDS = prompt_files.get("builder", "rerun_out_of_bounds")
RERUN_CUT_OFF = prompt_files.get("builder", "rerun_reply_cut_off")
SETUP_RERUN = prompt_files.get("setup", "rerun_hint")
RESULT_STAGE = {"design": "design", "setup": "setup", "solve": "simulate"}   # the stage names of a ResultRecord
MESH_KEYS = ("n_nodes", "n_tets", "shortest_edge_mm", "shortest_edge_at_mm", "size_max_mm", "sicn_min",
             "n_inverted", "volume_err", "mesh_s", "fidelity", "size_budget_mm", "est_nodes") + MESH_NUMBERS


# ---------------- hints for a rerun ----------------
def design_hint(script, why, reason=None):
    """For a design that did not produce a valid solid, or one that is over the mass limit (reason over_mass) or
    does not fit the envelope and keep-out boxes (out_of_bounds)."""
    text = {"over_mass": RERUN_OVER_MASS, "out_of_bounds": RERUN_OUT_OF_BOUNDS}.get(reason, RERUN_NO_SOLID)
    return prompt_files.fill(text, script=script, why=str(why)[:800])


def too_heavy(job, rec):
    """(mass in g, error text) when a valid design weighs more than the job's mass limit, else None. The mass is
    known as soon as the design exists (volume x density), and a part over the limit cannot pass, so it is not
    set up or simulated."""
    material = MATERIALS.get(job.requirements.material)
    volume = (rec.get("result") or {}).get("volume_mm3")
    if material is None or not volume:
        return None
    mass = volume * material["density_t_mm3"] * 1e6          # tonnes to grams
    limit = job.requirements.max_mass_g
    runlog.write("mass_check", mass_g=round(mass, 1), limit_g=limit, ok=mass <= limit)
    if mass <= limit:
        return None
    return mass, (f"The design weighs {mass:.0f} g ({volume / 1000:.0f} cm3 of {job.requirements.material}) and "
                  f"the mass limit is {limit:g} g, so it cannot pass and was not simulated.")


def size_fault(job, rec):
    """(code check, error text) when a valid design leaves the envelope or has material inside a keep-out box, else
    None. The simulation checks neither, so such a part is not set up or simulated. Raises when the part cannot be
    measured: it must not pass unchecked."""
    fit, why = cad_check.measure_fit(rec["script_path"].removesuffix(".py") + ".step", job)
    if fit is None:
        raise RuntimeError("the envelope and keep-out check could not run: " + why)
    runlog.write("fit_check", ok=not fit["flagged"], overshoot_mm=fit["overshoot_mm"],
                 keep_out_overlap=fit["keep_out_overlap"])
    if not fit["flagged"]:
        return None
    return fit, "\n".join(["The design does not fit, so it cannot pass and was not simulated."]
                          + cad_check.fit_problems(fit))


def length_hint():
    """For a Builder reply that was cut off at the context limit (there is no script to show)."""
    return RERUN_CUT_OFF


def setup_hint(why):
    """For a setup answer that was rejected or whose simulation failed."""
    return prompt_files.fill(SETUP_RERUN, why=str(why)[:800])


# ---------------- the face table kept next to a STEP file ----------------
def cache_path(step):
    """Where the face table of a STEP file is kept: attempt1.step -> attempt1.faces.json."""
    return pathlib.Path(step).with_suffix(".faces.json")


def read_faces(step):
    p = cache_path(step)
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except ValueError:
        return None


def cached_faces(step):
    """A list_faces function for run_setup: the table the design stage saved, else the real lister."""
    faces = read_faces(step)
    return {"ok": True, "faces": faces} if faces is not None else describe_faces(step)


def geometry_summary(rec, step):
    """Bounding box, volume and holes of a valid design. Saves the face table next to the STEP file so the
    setup stage does not list the faces again. A failed face lister is reported here and left to the setup
    stage, which fails with reason "faces" as in run_job."""
    res = rec["result"]
    g = {"bbox_mm": res.get("bbox_mm"), "volume_mm3": res.get("volume_mm3")}
    table = describe_faces(step)
    if not table["ok"]:
        g["faces_error"] = str(table["error"])[-300:]
        return g
    faces = table["faces"]
    cache_path(step).write_text(json.dumps(faces))
    cylinders = [f for f in faces if f["type"] == "Cylinder"]
    g.update(n_faces=len(faces), n_cylinders=len(cylinders),
             holes=[{"face": f["face"], "diameter_mm": round(hole_diameter_mm(f), 2),
                     "length_mm": max(f["extent_mm"]), "center_mm": f["center_mm"]} for f in cylinders])
    return g


def interface_summary(choice, step):
    """The chosen support and load faces with type, extent and area, from the face table saved with the design."""
    faces = {f["face"]: f for f in read_faces(step) or []}
    picked = choice or {}
    return {role: [{"face": n, "type": faces[n]["type"], "extent_mm": faces[n]["extent_mm"],
                    "area_mm2": faces[n]["area_mm2"]}
                   for n in picked.get(f"{role}_faces", []) if n in faces]
            for role in ("support", "load")}


def load_design(job, try_dir):
    """(try folder, design record, script path, STEP path) of the valid design saved in try_dir."""
    tdir = pathlib.Path(try_dir)
    rec = json.loads((tdir / job.design_id / "record.json").read_text())
    if rec["status"] != "success":
        raise ValueError(f"no valid design in {tdir}")
    script = rec["script_path"]
    return tdir, rec, script, script.removesuffix(".py") + ".step"


# ---------------- records ----------------
def launch_spend():
    """(Cost, {prompt, completion}, model calls) of the launch on this thread: what its own work measured (the
    stage's meter) and what its model calls used. AuCaM is charged these figures by the workflows that measured
    them (exec_campaign); the record only says what they were."""
    own = meter.current().totals() if meter.current() else meter.blank()
    asked, n_calls = calls.launch_spent()
    t = {k: own[k] + asked[k] for k in own}
    spend = Cost(cloud_tokens=t["cloud_tokens"], local_tokens=t["local_tokens"], cpu_core_s=round(t["cpu_s"], 3),
                 gpu_s=round(t["gpu_s"], 3), usd=round(t["usd"], 8))
    return spend, {"prompt": t["input_tokens"], "completion": t["output_tokens"]}, n_calls


def next_record_path(d, stage):
    sd = pathlib.Path(d) / "stages"
    sd.mkdir(parents=True, exist_ok=True)
    return sd / f"{len(list(sd.glob('*.json'))) + 1:02d}_{stage}.json"


def cancelled_result(job, stage, why, design_rec=None):
    """The cancelled ResultRecord run_job writes: `stage` is the one that did not start."""
    rec = design_rec or {}
    ok = rec.get("status") == "success"
    return ResultRecord(
        design_id=job.design_id, round=job.round, status="cancelled", stage=stage,
        error=f"cancelled before {stage}: {why}"[:1500], reason="cancelled", resume_at=PREVIOUS[stage],
        attempts=len(rec.get("attempts", [])),
        step_path=rec["script_path"].removesuffix(".py") + ".step" if ok else None)


def finalize_result(base, records):
    """Add what run_job adds to its record: designs made, seconds per stage, what its launches used.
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
        "cost": Cost(**{k: round(sum(getattr(r.spend, k) for r in records), 8) for k in Cost.model_fields})})


class Launch:
    """What the three stage functions share: the launch id and folder, and the StageRecord every launch ends
    with."""

    def __init__(self, job: JobSpec, stage, settings: RunSettings, workdir, hint, launch_no, run_id):
        self.job, self.stage, self.settings = job, stage, settings
        self.hint, self.launch_no, self.run_id = hint, launch_no, run_id
        self.launch_id = uuid.uuid4().hex[:8]
        self.t0 = time.time()
        self.cpu0 = time.thread_time()   # CPU time of this launch's own thread (glue, checks, metrics)
        self.dir = pathlib.Path(workdir) / job.design_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = next_record_path(self.dir, stage)
        self.seconds = None          # the record's seconds; None means the whole launch, under the stage's name

    def finish(self, status, reason=None, error=None, result=None, **extra):
        """Build the StageRecord with what the launch used, save it and return it. First counts the CPU time of
        the launch's own thread (a subprocess's CPU time is not measured: AuCaM charges the cores the stage claimed
        times its run time)."""
        seconds = self.seconds if self.seconds is not None else {self.stage: time.time() - self.t0}
        meter.book_row({"cpu_core_s": time.thread_time() - self.cpu0})
        spend, tokens, n_llm = launch_spend()
        rec = StageRecord(
            design_id=self.job.design_id, stage=self.stage, launch_id=self.launch_id, launch_no=self.launch_no,
            status=status, reason=reason, error=None if error is None else str(error)[-1500:],
            settings=self.settings, hint_given=self.hint is not None, started_at=self.t0, ended_at=time.time(),
            seconds={k: round(v, 2) for k, v in seconds.items()}, spend=spend, tokens=tokens, llm_calls=n_llm,
            record_path=str(self.path), result=None if result is None else result.model_dump(), **extra)
        self.path.write_text(rec.model_dump_json(indent=2))
        return rec

    def cancelled(self, why, design_rec=None, **extra):
        """The record of a launch that was cancelled before it started."""
        stage = RESULT_STAGE[self.stage]
        return self.finish("cancelled", "cancelled", f"cancelled before {stage}: {why}",
                           result=cancelled_result(self.job, stage, why, design_rec), **extra)

    def stopped(self, design_rec=None, why=None, **extra):
        """The record of a launch cut off while it ran: the campaign ended and the grace period ran out, AuCaM
        cancelled the launch, or one of its model calls could not be made (`why`)."""
        stage = RESULT_STAGE[self.stage]
        why = f"stopped during {stage}: {why or 'the campaign had ended'}"
        result = cancelled_result(self.job, stage, why, design_rec).model_copy(update={"error": why})
        return self.finish("cancelled", "cancelled", why, result=result, **extra)

    def crashed(self):
        """The record of an exception inside the stage: a failed launch that carries the traceback."""
        tb = traceback.format_exc()
        result = ResultRecord(design_id=self.job.design_id, round=self.job.round, status="failed",
                              stage=RESULT_STAGE[self.stage], reason="exception", error=tb[-1500:])
        return self.finish("failed", "exception", tb, result=result)


# ---------------- design ----------------
def design_stage(job: JobSpec, settings: RunSettings, workdir, *, hint=None, launch_no=1, cancel=None,
                 run_id=None) -> StageRecord:
    """One design launch: settings.design_attempts Builder attempts, then the CAD gate result.
    hint: text appended to the Builder prompt (a rerun). cancel: see pipeline.stop_reason; checked once, before
    the Builder is called."""
    launch = Launch(job, "design", settings, workdir, hint, launch_no, run_id)
    (launch.dir / "job.json").write_text(job.model_dump_json(indent=2))
    try:
        why = stop_reason(cancel)
        if why:
            return launch.cancelled(why)
        return _make_design(launch)
    except stopper.Stopped as e:
        return launch.stopped(why=str(e))
    except Exception:
        return launch.crashed()


def _make_design(launch):
    """Run the Builder in a new tryN/ folder and record how it went."""
    job, settings = launch.job, launch.settings
    folder = launch.dir / f"try{len(try_dirs(launch.dir)) + 1}"
    rec = run_design(job.builder_prompt(), max_attempts=settings.design_attempts, workdir=str(folder),
                     temperature=settings.design_temperature, parent_context=launch.hint,
                     seed=job.seed if settings.seed is None else settings.seed,
                     design_id=job.design_id, profile=settings.profile, timeout_s=settings.timeout_s)
    review = None
    heavy = too_heavy(job, rec) if rec["status"] == "success" else None     # over the mass limit: no review either
    if rec["status"] == "success" and heavy is None and settings.cad_review_rounds > 0:    # picture review and rebuild
        rec, review = review_design(job, rec, folder, rounds=settings.cad_review_rounds, profile=settings.profile,
                                    temperature=settings.design_temperature,
                                    attempts=max(settings.design_attempts, 2),
                                    seed=job.seed if settings.seed is None else settings.seed,
                                    context=launch.hint, over_limit=lambda new: too_heavy(job, new),
                                    timeout_s=settings.timeout_s)
        heavy = too_heavy(job, rec)          # the review keeps no rebuild over the limit; checked again anyway
    if review is None:
        why = ("no valid design" if rec["status"] != "success" else
               "over the mass limit" if heavy is not None else "cad_review_rounds is 0")
        runlog.write("cad_review_skipped", why=why)
    attempts = rec.get("attempts", [])
    info = dict(try_dir=str(folder), script_sha=attempts[-1].get("script_sha") if attempts else None)
    if rec["status"] != "success":
        res = result_from_records(job, rec)
        last = folder / job.design_id / f"attempt{len(attempts)}.py"
        return launch.finish("failed", res.reason, res.error, result=res,
                             script_path=str(last) if attempts and last.exists() else None, **info)
    step = rec["script_path"].removesuffix(".py") + ".step"
    outside = size_fault(job, rec) if heavy is None else None      # after the review, which may have fixed it
    if heavy is not None or outside is not None:
        geometry = {"bbox_mm": rec["result"].get("bbox_mm"), "volume_mm3": rec["result"].get("volume_mm3")}
        if heavy is not None:
            mass, why = heavy
            reason, metrics = "over_mass", Metrics(mass_g=mass)
            geometry["mass_g"] = round(mass, 1)
        else:
            geometry["fit"], why = outside
            reason, metrics = "out_of_bounds", Metrics()
        res = ResultRecord(design_id=job.design_id, round=job.round, status="failed", stage="design", reason=reason,
                           error=why[:1500], attempts=len(attempts), step_path=step, metrics=metrics)
        if review is not None:
            geometry["cad_review"] = review
        return launch.finish("failed", reason, why, result=res, script_path=rec["script_path"], step_path=step,
                             geometry=geometry, **info)
    geometry = geometry_summary(rec, step)
    if review is not None:
        geometry["cad_review"] = review     # what the picture review found and whether it rebuilt the design
    return launch.finish("success", script_path=rec["script_path"], step_path=step, geometry=geometry, **info)


# ---------------- setup: the setup agent picks the faces ----------------
def setup_stage(job: JobSpec, settings: RunSettings, workdir, try_dir, *, choice=None, hint=None, launch_no=1,
                cancel=None, run_id=None) -> StageRecord:
    """One setup launch on the design saved in try_dir: the setup agent answers (settings.setup_attempts
    answers; 1 means no double-check and no in-stage repair) and the code check accepts or rejects the choice.
    Nothing is meshed or solved: a success carries the choice, the chosen faces with their extents, the picture
    path and the agent's doubts as warnings, and no result record. A failure carries the result record, with
    run_job's reasons (faces, interface_missing, invalid_choice, llm_error).

    With settings.setup_prepares the choice is also checked by a model, and the part is meshed and its input deck
    written here (setup_agent.run_checked_setup), so the solve only solves. choice then keeps those faces and only
    meshes again. Further reasons: face_review, redesign, and simulation at stage mesh or inp.
    cancel is checked once, before the setup agent is called."""
    launch = Launch(job, "setup", settings, workdir, hint, launch_no, run_id)
    design_rec = None
    try:
        tdir, design_rec, script, step = load_design(job, try_dir)
        why = stop_reason(cancel)
        if why:
            return launch.cancelled(why, design_rec, try_dir=str(tdir))
        if settings.setup_prepares:
            return _prepare_setup(launch, tdir, design_rec, script, step, choice)
        return _choose_faces(launch, tdir, design_rec, script, step)
    except stopper.Stopped as e:
        return launch.stopped(design_rec, why=str(e), try_dir=str(try_dir))
    except Exception:
        return launch.crashed()


def _choose_faces(launch, tdir, design_rec, script, step):
    """Ask the setup agent for the support and load faces and record its answer."""
    job, settings = launch.job, launch.settings
    setup_dir = fresh(tdir / "setup")
    out = run_setup(job, step, design_rec["result"]["volume_mm3"], workdir=setup_dir,
                    max_attempts=settings.setup_attempts, profile=settings.profile,
                    temperature=settings.setup_temperature, seed=settings.seed, solve=False,
                    use_schema=settings.use_schema, timeout_s=settings.timeout_s, view=settings.view,
                    list_faces=cached_faces, hint=launch.hint)
    common = dict(try_dir=str(tdir), script_path=script, step_path=step, setup_dir=str(setup_dir),
                  view_path=out["view_path"], choice=out.get("choice"),
                  interface_faces=interface_summary(out.get("choice"), step), warnings=list(out["warnings"]),
                  signals={"geometry_fault": geometry_fault(out)})
    if out["status"] == "success":
        return launch.finish("success", **common)
    res = result_from_records(job, design_rec, out["sim"], view_path=out["view_path"], reason=out["reason"])
    return launch.finish("failed", res.reason, res.error, result=res, **common)


def _prepare_setup(launch, tdir, design_rec, script, step, choice):
    """Faces (checked), mesh and input deck: everything before the solve."""
    job, settings = launch.job, launch.settings
    setup_dir = fresh(tdir / "setup")
    out = run_checked_setup(job, step, design_rec["result"]["volume_mm3"], setup_dir,
                            radius_file=tdir / "radius.json", choice=choice, max_attempts=settings.setup_attempts,
                            profile=settings.profile, temperature=settings.setup_temperature, seed=settings.seed,
                            use_schema=settings.use_schema, timeout_s=settings.timeout_s, view=settings.view,
                            max_nodes=settings.max_nodes,
                            mesh_numbers={k: getattr(settings, k) for k in MESH_NUMBERS},
                            list_faces=cached_faces, hint=launch.hint)
    common = dict(try_dir=str(tdir), script_path=script, step_path=step, setup_dir=str(setup_dir),
                  view_path=out["view_path"], choice=out["choice"],
                  interface_faces=interface_summary(out["choice"], step), warnings=list(out["warnings"]),
                  mesh={k: out["mesh"][k] for k in MESH_KEYS if k in out["mesh"]},
                  signals={"geometry_fault": out["redesign"] or geometry_fault(out)})
    if out["status"] == "success":
        return launch.finish("success", **common)
    res = result_from_records(job, design_rec, out["sim"], view_path=out["view_path"], reason=out["reason"])
    return launch.finish("failed", res.reason, res.error, result=res, **common)


# ---------------- solve: mesh, input deck, solver, metrics ----------------
def solve_stage(job: JobSpec, settings: RunSettings, workdir, try_dir, choice, *, setup_dir=None, view_path=None,
                setup_warnings=(), hint=None, launch_no=1, cancel=None, run_id=None) -> StageRecord:
    """One solve launch on the design saved in try_dir with the given face choice ({support_faces, load_faces}):
    mesh at settings.fidelity under settings.max_nodes, input deck, solve, checks and metrics. No model call.
    setup_dir, view_path and setup_warnings come from the setup record: the solver files go to
    <setup_dir>/attempt1 (attempt1_2 and so on for a re-solve), the picture path and the setup agent's doubts
    are carried into the result record as run_setup does. The record always carries a result.
    With settings.setup_prepares the mesh and input deck are the ones setup left in setup_dir, and only the solver
    and the metrics run here.
    cancel is checked once, before the solve."""
    launch = Launch(job, "solve", settings, workdir, hint, launch_no, run_id)
    launch.seconds = {"simulate": 0.0}
    design_rec, common = None, {}
    try:
        tdir, design_rec, script, step = load_design(job, try_dir)
        common = dict(try_dir=str(tdir), script_path=script, step_path=step, setup_dir=setup_dir,
                      view_path=view_path, choice=choice, interface_faces=interface_summary(choice, step),
                      fidelity=None if settings.setup_prepares else settings.fidelity)
        why = stop_reason(cancel)
        if why:
            return launch.cancelled(why, design_rec, **common)
        sim = _simulate(launch, tdir, design_rec, step, choice, setup_dir)
        return _solve_record(launch, design_rec, sim, view_path, setup_warnings, common)
    except stopper.Stopped as e:
        return launch.stopped(design_rec, why=str(e), **common)
    except Exception:
        return launch.crashed()


def _simulate(launch, tdir, design_rec, step, choice, setup_dir):
    """Mesh, deck, solver and metrics for the chosen faces. The time goes to the record's `simulate` seconds."""
    job, settings = launch.job, launch.settings
    solve_dir = fresh(pathlib.Path(setup_dir or tdir / "setup") / "attempt1")
    extra = {} if settings.solver_threads == 1 else {"solver_threads": settings.solver_threads}
    t0 = time.perf_counter()
    try:
        if settings.setup_prepares:
            return solve_prepared(setup_dir, solve_dir, timeout_s=settings.timeout_s,
                                  solver_threads=settings.solver_threads)
        return run_simulation(step, design_rec["result"]["volume_mm3"], choice["support_faces"],
                              choice["load_faces"], job.requirements.load, job.requirements.material,
                              support_dofs=tuple(job.support_dofs), fidelity=settings.fidelity, workdir=solve_dir,
                              timeout_s=settings.timeout_s, max_nodes=settings.max_nodes,
                              load_point=job.requirements.load_point, **extra)
    finally:
        launch.seconds["simulate"] += time.perf_counter() - t0


def _solve_record(launch, design_rec, sim, view_path, setup_warnings, common):
    """The StageRecord of a finished solve, with its result record and the signals the controller reads."""
    sim = {**sim, "warnings": list(sim.get("warnings", [])) + list(setup_warnings)}
    ok = sim["status"] == "success"
    reason = None if ok else "simulation"
    res = result_from_records(launch.job, design_rec, sim, view_path=view_path, reason=reason)
    as_setup_saw_it = {"status": sim["status"], "reason": reason, "stage": sim.get("stage") or "simulate",
                       "error": str(sim.get("error"))}
    signals = {"geometry_fault": geometry_fault(as_setup_saw_it),
               "fixable_by_setup": (not ok) and fixable_by_setup(sim)}
    mesh = {k: sim["mesh"][k] for k in MESH_KEYS if k in (sim.get("mesh") or {})}
    return launch.finish("success" if ok else "failed", res.reason, res.error, result=res,
                         warnings=list(res.warnings), signals=signals, mesh=mesh, **common)
