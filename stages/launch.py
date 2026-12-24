"""The three stages of a design, one AuCaM workflow each.

    design_stage(job, settings, workdir)                   the Builder writes the CAD script, code and pictures check it
    setup_stage(job, settings, workdir, try_dir)           the setup agent picks the faces, code meshes and writes the deck
    solve_stage(job, settings, workdir, try_dir, choice)   the solver and the metrics, no model call

Each call is one launch: it never raises, saves <workdir>/<design_id>/stages/NN_<stage>.json and returns that
StageRecord. A stage does not decide what follows; the controller does. The files of a design are in tryN/ (one per
design launch), tryN/setup/ (setup_2 and so on when setup is redone) and tryN/setup/attempt1/ (the solve).

A rerun is a new launch with a hint: the texts are in prompts/builder.md and prompts/setup.md.
"""
import json
import pathlib
import time
import traceback
import uuid

from agents import cad_check
from agents.cad_review import review_design
from agents.repair_loop import run_design
from agents.setup_agent import MESH_NUMBERS, fixable_by_setup, run_checked_setup, run_setup
from campaign import calls
from core import files
from core import meter
from core import processes
from core import runlog
from core.schemas import (Cost, JobSpec, Metrics, ResultRecord, RunSettings, StageRecord,
                          result_from_records)
from stages.design import too_heavy
from stages.prepare import MESH_LEVELS, describe_faces, hole_diameter_mm, prepare_deck, save_prepared
from stages.solve import solve_deck

RERUN_NO_SOLID = files.prompt("builder", "rerun_no_solid")
RERUN_OVER_MASS = files.prompt("builder", "rerun_over_mass")
RERUN_OUT_OF_BOUNDS = files.prompt("builder", "rerun_out_of_bounds")
RERUN_CUT_OFF = files.prompt("builder", "rerun_reply_cut_off")
RERUN_SETUP_IMPOSSIBLE = files.prompt("builder", "rerun_setup_impossible")
SETUP_RERUN = files.prompt("setup", "rerun_hint")
RESULT_STAGE = {"design": "design", "setup": "setup", "solve": "simulate"}   # the stage names of a ResultRecord
PREVIOUS = {"design": "design", "setup": "design", "simulate": "setup"}      # the stage before each, for resume_at
MESH_KEYS = ("n_nodes", "n_tets", "shortest_edge_mm", "shortest_edge_at_mm", "size_max_mm", "sicn_min",
             "n_inverted", "volume_err", "mesh_s", "fidelity", "size_budget_mm", "est_nodes") + MESH_NUMBERS


# ---------------- small helpers ----------------
def stop_reason(cancel):
    """None to carry on, otherwise why not. cancel: None, or a function that returns a reason or None."""
    return cancel() if cancel else None


def fresh(path):
    """path, or path_2, path_3, ... whichever does not exist yet."""
    out, k = path, 1
    while out.exists():
        k += 1
        out = path.with_name(f"{path.name}_{k}")
    return out


def try_dirs(d):
    """The design's tryN folders."""
    return [p for p in d.glob("try*") if p.name[3:].isdigit()]


def geometry_fault(reason, stage, error):
    """Could a different design cure this setup or solve failure? Yes for a missing face, a failed face list and a
    failed mesh; no for a confused setup agent, a model error or a timeout."""
    if reason in ("interface_missing", "faces"):
        return True
    return reason == "simulation" and stage == "mesh" and "timeout" not in str(error)


# ---------------- hints for a rerun ----------------
def design_hint(script, why, reason=None):
    """For a design that did not produce a valid solid, or one that is over the mass limit (reason over_mass) or
    does not fit the envelope and keep-out boxes (out_of_bounds)."""
    text = {"over_mass": RERUN_OVER_MASS, "out_of_bounds": RERUN_OUT_OF_BOUNDS}.get(reason, RERUN_NO_SOLID)
    return files.fill(text, script=script, why=str(why)[:800])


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


def retry_prompt(script, why):
    """For a valid design that could not be set up or meshed."""
    return files.fill(RERUN_SETUP_IMPOSSIBLE, script=script, why=str(why)[:800])


def setup_hint(why):
    """For a setup answer that was rejected or whose simulation failed."""
    return files.fill(SETUP_RERUN, why=str(why)[:800])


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
    setup stage does not list the faces again. A failed face list is left to the setup stage, which fails with
    reason "faces"."""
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
    """The ResultRecord of a cancelled launch: `stage` is the one that did not start."""
    rec = design_rec or {}
    ok = rec.get("status") == "success"
    return ResultRecord(
        design_id=job.design_id, round=job.round, status="cancelled", stage=stage,
        error=f"cancelled before {stage}: {why}"[:1500], reason="cancelled", resume_at=PREVIOUS[stage],
        attempts=len(rec.get("attempts", [])),
        step_path=rec["script_path"].removesuffix(".py") + ".step" if ok else None)


def finalize_result(base, records):
    """Add what the whole design took: designs made, seconds per stage, what its launches used.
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

    def fidelity(self):
        """The mesh level of this launch. None in llm mode, where a model picks the mesh numbers."""
        return None if self.settings.setup_prepares else self.settings.fidelity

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
    hint: text appended to the Builder prompt (a rerun). cancel: see stop_reason; checked once, before the Builder is
    called."""
    launch = Launch(job, "design", settings, workdir, hint, launch_no, run_id)
    (launch.dir / "job.json").write_text(job.model_dump_json(indent=2))
    try:
        why = stop_reason(cancel)
        if why:
            return launch.cancelled(why)
        return _make_design(launch)
    except processes.Stopped as e:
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


# ---------------- setup: faces, mesh and input deck ----------------
def setup_stage(job: JobSpec, settings: RunSettings, workdir, try_dir, *, choice=None, view_path=None,
                setup_warnings=(), hint=None, launch_no=1, cancel=None, run_id=None) -> StageRecord:
    """One setup launch on the design saved in try_dir: choose the faces, mesh the part, write the input deck.

    choice: keep these faces and only mesh again (a finer re-solve); view_path and setup_warnings are then those of the
    setup that chose them. With settings.setup_prepares (llm mode) a cloud model checks the faces and picks and judges
    the mesh; otherwise the mesh is settings.fidelity's level and code judges it.

    A failure carries a result record. Its reason is faces, interface_missing, invalid_choice, llm_error, face_review,
    redesign, or simulation (stage mesh or inp)."""
    launch = Launch(job, "setup", settings, workdir, hint, launch_no, run_id)
    design_rec = None
    try:
        tdir, design_rec, script, step = load_design(job, try_dir)
        why = stop_reason(cancel)
        if why:
            return launch.cancelled(why, design_rec, try_dir=str(tdir))
        setup_dir = fresh(tdir / "setup")
        volume = design_rec["result"]["volume_mm3"]
        if settings.setup_prepares:
            out = run_checked_setup(job, step, volume, setup_dir, radius_file=tdir / "radius.json", choice=choice,
                                    mesh_numbers={k: getattr(settings, k) for k in MESH_NUMBERS},
                                    max_nodes=settings.max_nodes, **_agent_options(launch))
        else:
            out = _pick_and_mesh(launch, step, volume, setup_dir, choice, view_path, setup_warnings)
        return _setup_record(launch, design_rec, out, try_dir=str(tdir), script_path=script, step_path=step,
                             setup_dir=str(setup_dir))
    except processes.Stopped as e:
        return launch.stopped(design_rec, why=str(e), try_dir=str(try_dir))
    except Exception:
        return launch.crashed()


def _agent_options(launch):
    s = launch.settings
    return dict(max_attempts=s.setup_attempts, profile=s.profile, temperature=s.setup_temperature, seed=s.seed,
                use_schema=s.use_schema, timeout_s=s.timeout_s, view=s.view, list_faces=cached_faces, hint=launch.hint)


def _pick_and_mesh(launch, step, cad_volume_mm3, setup_dir, choice, view_path, warnings):
    """static, rules and mixed: the setup agent picks the faces (unless `choice` is given), then code meshes at the
    fidelity level and writes the deck."""
    if choice is None:
        out = run_setup(launch.job, step, setup_dir, **_agent_options(launch))
        if out["status"] != "success":
            return out
    else:
        out = {"status": "success", "reason": None, "stage": "setup", "error": None, "choice": choice,
               "warnings": list(warnings), "view_path": view_path, "sim": None}
    table = cached_faces(step)
    if not table["ok"]:
        raise RuntimeError("the face list failed: " + table["error"])
    s, folder = launch.settings, setup_dir / "mesh1"
    record = prepare_deck(launch.job, step, cad_volume_mm3, table["faces"], out["choice"], folder,
                          **MESH_LEVELS[s.fidelity], fidelity=s.fidelity, max_nodes=s.max_nodes, timeout_s=s.timeout_s)
    out["mesh"] = record["mesh"]
    if record["stage"] is None:
        save_prepared(setup_dir, folder, record, cad_volume_mm3)
        return out
    return {**out, "status": "failed", "reason": "simulation", "stage": record["stage"], "error": record["error"],
            "sim": {**record, "warnings": record["warnings"] + out["warnings"]}}


def _setup_record(launch, design_rec, out, **paths):
    ok, mesh = out["status"] == "success", out.get("mesh") or {}
    fault = not ok and (out.get("redesign", False) or geometry_fault(out["reason"], out["stage"], out["error"]))
    common = dict(view_path=out["view_path"], choice=out["choice"],
                  interface_faces=interface_summary(out["choice"], paths["step_path"]), warnings=list(out["warnings"]),
                  mesh={k: mesh[k] for k in MESH_KEYS if k in mesh}, fidelity=launch.fidelity(),
                  signals={"geometry_fault": fault, "fixable_by_setup": not ok and out["reason"] == "simulation"
                           and fixable_by_setup(out["stage"], out["error"])}, **paths)
    if ok:
        return launch.finish("success", **common)
    res = result_from_records(launch.job, design_rec, out["sim"], view_path=out["view_path"], reason=out["reason"])
    return launch.finish("failed", res.reason, res.error, result=res, **common)


# ---------------- solve: solver and metrics ----------------
def solve_stage(job: JobSpec, settings: RunSettings, workdir, try_dir, choice, *, setup_dir, view_path=None,
                setup_warnings=(), hint=None, launch_no=1, cancel=None, run_id=None) -> StageRecord:
    """One solve launch of the deck that setup left in setup_dir, in <setup_dir>/attempt1 (attempt1_2 and so on for a
    re-solve). No model call. choice, view_path and setup_warnings come from the setup record and are carried into
    the result record, which a solve always has."""
    launch = Launch(job, "solve", settings, workdir, hint, launch_no, run_id)
    launch.seconds = {"simulate": 0.0}
    design_rec, common = None, {}
    try:
        tdir, design_rec, script, step = load_design(job, try_dir)
        common = dict(try_dir=str(tdir), script_path=script, step_path=step, setup_dir=setup_dir,
                      view_path=view_path, choice=choice, interface_faces=interface_summary(choice, step),
                      fidelity=launch.fidelity())
        why = stop_reason(cancel)
        if why:
            return launch.cancelled(why, design_rec, **common)
        t0 = time.perf_counter()
        try:
            sim = solve_deck(setup_dir, fresh(pathlib.Path(setup_dir) / "attempt1"), timeout_s=settings.timeout_s,
                             threads=settings.solver_threads)
        finally:
            launch.seconds["simulate"] = time.perf_counter() - t0
        return _solve_record(launch, design_rec, sim, view_path, setup_warnings, common)
    except processes.Stopped as e:
        return launch.stopped(design_rec, why=str(e), **common)
    except Exception:
        return launch.crashed()


def _solve_record(launch, design_rec, sim, view_path, setup_warnings, common):
    """The StageRecord of a finished solve, with its result record and the signals the controller reads."""
    sim = {**sim, "warnings": sim["warnings"] + list(setup_warnings)}
    ok = sim["status"] == "success"
    res = result_from_records(launch.job, design_rec, sim, view_path=view_path, reason=None if ok else "simulation")
    signals = {"geometry_fault": False, "fixable_by_setup": not ok and fixable_by_setup(sim["stage"], sim["error"])}
    mesh = {k: sim["mesh"][k] for k in MESH_KEYS if k in sim["mesh"]}
    return launch.finish("success" if ok else "failed", res.reason, res.error, result=res,
                         warnings=list(res.warnings), signals=signals, mesh=mesh, **common)
