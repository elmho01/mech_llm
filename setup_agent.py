"""Setup agent: an LLM picks the support and load faces, code checks the pick, and a
failed solve goes back to the LLM with the error.

    out = run_setup(job, step_path, cad_volume_mm3)
    record = result_from_records(job, design_rec, out["sim"])

The agent chooses face numbers only. The force, material, blocked directions and
mesh fidelity come from the job spec. It never sees an answer key.
"""
import json, math, os, pathlib, time

import ledger, llm
import visualize
from bores import expand, merge_bores, representatives
from faces import describe_faces
from schemas import Strict
from sim_job import run_simulation

SIZE_TOL_MM = 0.6      # a declared hole diameter against a face's extent
TWIN_TOL_MM = 0.2      # two cylinder faces this close in size count as alike
MAX_FACES = 300        # more than this will not fit the local model's context
LONG_BORE_RATIO = 4.0  # a chosen hole longer than this many diameters is queried
FAR_FACTOR = 2.5       # a support farther than this many typical spacings from the others is queried

SYSTEM = """You set up a static finite element analysis of one part. From the face table,
choose the faces that are held fixed (support) and the faces the force acts on (load).

Reading the face table:
- center is the middle of the face and extent is the size of its bounding box, both as [x, y, z] in mm.
- A round hole is a face of type Cylinder. Two of its extents equal the hole diameter and the
  third is its length, along the hole axis.
- A flat face is of type Plane. Its extent is 0 along the direction it faces.

Modelling convention:
- A bolted or pinned hole is represented by the cylindrical face inside the hole, not by the
  flat face around it.
- A welded, bonded or loaded flat surface is represented by that flat face.

Rules:
- Use only face numbers from the table. A face cannot be both support and load.
- List every face that belongs to an interface, for example all bolt holes, not just one.
- If the part has no face that matches a required interface, leave that group empty and name
  the interface in "missing". Never substitute a different face.

Return only one JSON object:
{"support": {"faces": [numbers], "face_type": "Plane" or "Cylinder", "diameter_mm": number or null},
 "load":    {"faces": [numbers], "face_type": "Plane" or "Cylinder", "diameter_mm": number or null},
 "missing": [strings],
 "note": "one short sentence"}
face_type and diameter_mm describe the interface the requirements ask for. Give diameter_mm for
holes and null for flat faces."""


class FaceGroup(Strict):
    faces: list[int]
    face_type: str
    diameter_mm: float | None = None


class SetupChoice(Strict):
    support: FaceGroup
    load: FaceGroup
    missing: list[str]
    note: str


# ---------------- prompt ----------------
def face_table(faces):
    def line(f):
        text = (f"face {f['face']}: {f['type']}, area {f['area_mm2']}, "
                f"center {f['center_mm']}, extent {f['extent_mm']}")
        if f.get("pieces"):         # a bore the CAD file stores in several faces, shown as one
            text += (f" (one hole, stored as CAD faces {'+'.join(map(str, f['pieces']))}; "
                     f"choosing {f['face']} chooses all of them)")
        return text
    return "\n".join(line(f) for f in faces)


def user_prompt(job, faces):
    r = job.requirements
    axes = ", ".join("xyz"[d - 1] for d in job.support_dofs)
    return "\n".join([
        r.frame,
        f"Interfaces required: {r.interfaces}",
        f"Total load (fx, fy, fz) in N: {tuple(r.load)}",
        f"Support faces will be fixed in: {axes}",
        "", "Face table:", face_table(faces)])


# ---------------- code check ----------------
def check_choice(choice, faces):
    """Problems that code can find without knowing the right answer."""
    by_id = {f["face"]: f for f in faces}
    problems = []
    for role in ("support", "load"):
        g = getattr(choice, role)
        if not g.faces:
            problems.append(f'{role}: no faces chosen. Choose them, or name the interface in "missing"')
            continue
        if len(set(g.faces)) != len(g.faces):
            problems.append(f"{role}: a face is listed twice")
        unknown = sorted(set(g.faces) - set(by_id))
        if unknown:
            problems.append(f"{role}: faces {unknown} are not in the table")
        if g.face_type == "Cylinder" and g.diameter_mm is None:
            problems.append(f"{role}: give diameter_mm for a cylindrical interface")
        for n in sorted(set(g.faces) & set(by_id)):
            f = by_id[n]
            if f["type"] != g.face_type:
                problems.append(f"{role}: face {n} is a {f['type']}, but you described a {g.face_type}")
            elif (g.face_type == "Cylinder" and g.diameter_mm is not None
                  and not any(abs(e - g.diameter_mm) <= SIZE_TOL_MM for e in f["extent_mm"])):
                problems.append(f"{role}: face {n} has extent {f['extent_mm']}, "
                                f"which does not fit a {g.diameter_mm:g} mm diameter")
    both = sorted(set(choice.support.faces) & set(choice.load.faces))
    if both:
        problems.append(f"faces {both} are listed as both support and load")
    return problems


def unpicked_twins(choice, faces):
    """Cylinder faces the agent left out that are the same size as ones it chose.
    A likely sign of a missed bolt hole, but not proof, so it is only asked about once."""
    picked = set(choice.support.faces) | set(choice.load.faces)
    size = lambda f: sorted(f["extent_mm"])
    chosen = [size(f) for f in faces if f["face"] in picked and f["type"] == "Cylinder"]
    return sorted(f["face"] for f in faces
                  if f["face"] not in picked and f["type"] == "Cylinder"
                  and any(all(abs(a - b) <= TWIN_TOL_MM for a, b in zip(size(f), s)) for s in chosen))


def unpicked_pieces(choice, faces):
    """Cylinder faces the agent left out that sit against a chosen cylinder: closer than its
    longest side. A sign that a bore the CAD split into two faces was only half picked."""
    picked = set(choice.support.faces) | set(choice.load.faces)
    chosen = [f for f in faces if f["face"] in picked and f["type"] == "Cylinder"]
    return sorted(f["face"] for f in faces
                  if f["face"] not in picked and f["type"] == "Cylinder"
                  and any(math.dist(f["center_mm"], c["center_mm"]) <= max(c["extent_mm"]) for c in chosen))


def long_bores(choice, faces):
    """Chosen holes much longer than they are wide: a hole through the whole part, not one in a flange."""
    by_id = {f["face"]: f for f in faces}
    out = set()
    for role in ("support", "load"):
        g = getattr(choice, role)
        if g.face_type != "Cylinder" or g.diameter_mm is None:
            continue
        out |= {n for n in g.faces if n in by_id and by_id[n]["type"] == "Cylinder"
                and max(by_id[n]["extent_mm"]) > LONG_BORE_RATIO * g.diameter_mm}
    return sorted(out)


def far_supports(choice, faces):
    """Support holes much farther from the other support holes than those are from each other.
    Faces that sit against each other (two halves of one bore) count as one hole. Needs three
    holes, and is skipped when the supports are not holes."""
    if choice.support.face_type != "Cylinder":
        return []
    by_id = {f["face"]: f for f in faces}
    groups = []
    for n in sorted(set(choice.support.faces) & set(by_id)):
        f = by_id[n]
        for g in groups:
            ref = by_id[g[0]]
            if math.dist(f["center_mm"], ref["center_mm"]) <= max(max(f["extent_mm"]), max(ref["extent_mm"])):
                g.append(n)
                break
        else:
            groups.append([n])
    if len(groups) < 3:
        return []
    centre = [[sum(by_id[n]["center_mm"][k] for n in g) / len(g) for k in range(3)] for g in groups]
    near = [min(math.dist(centre[i], centre[j]) for j in range(len(groups)) if j != i)
            for i in range(len(groups))]
    out = []
    for i, g in enumerate(groups):
        rest = sorted(v for j, v in enumerate(near) if j != i)
        if rest[len(rest) // 2] > 0 and near[i] > FAR_FACTOR * rest[len(rest) // 2]:
            out += g
    return sorted(out)


def find_doubts(choice, faces):
    """Things worth asking about once. None of them is proof that the choice is wrong."""
    found = {"unpicked": sorted(set(unpicked_twins(choice, faces)) | set(unpicked_pieces(choice, faces))),
             "long": long_bores(choice, faces), "far": far_supports(choice, faces)}
    return {k: v for k, v in found.items() if v}


def doubt_message(doubts):
    parts = []
    if "unpicked" in doubts:
        parts.append(f"Faces {doubts['unpicked']} are cylinders that look like part of an interface you "
                     "chose (the same size, or touching a chosen face, for example the other half of a "
                     "bore that the CAD split into two faces), and you left them out. If they belong to "
                     "the interface, include them.")
    if "long" in doubts:
        parts.append(f"Faces {doubts['long']} are holes much longer than their diameter. A bolted or "
                     "pinned hole normally sits in a thin flange, so check that these are the interface "
                     "and not a hole running through the whole part.")
    if "far" in doubts:
        parts.append(f"Support faces {doubts['far']} are far from the other support faces. Check that "
                     "they belong to the same mounting interface.")
    return "\n".join(parts) + "\nIf your answer is already right, repeat it. Otherwise return the complete corrected JSON object."


def doubt_warnings(doubts):
    names = {"unpicked": "cylinder faces {} look like part of a chosen interface but are unused",
             "long": "chosen holes {} are much longer than their diameter",
             "far": "support faces {} are far from the other supports"}
    return [names[k].format(v) for k, v in doubts.items()]


def fixable_by_setup(sim):
    """Could a different face choice cure this simulation failure?"""
    stage, error = sim.get("stage"), str(sim.get("error"))
    if stage in ("inputs", "inp"):
        return "timeout" not in error
    if stage == "solve":
        return "timeout" not in error and "not found on PATH" not in error
    if stage == "results":
        return "missing results sections" not in error
    return False       # faces and mesh failures belong to the geometry


# ---------------- the loop ----------------
def run_setup(job, step_path, cad_volume_mm3, workdir=None, max_attempts=3, profile=None,
              temperature=0.1, seed=None, solve=True, use_schema=True, timeout_s=300, view=None,
              simulate=run_simulation, list_faces=describe_faces):
    """Choose faces for one STEP file and simulate it.

    max_attempts counts the LLM's answers, repairs included. A request to double-check
    (missing interface, or doubts about the choice: look-alike or touching holes left out, holes
    much longer than wide, a support far from the others) adds one answer, once each, and is
    skipped when max_attempts is 1, which therefore means no feedback of any kind.

    Returns {"design_id", "status", "reason", "stage", "error", "choice", "attempts",
    "warnings", "sim"}. reason is None on success, otherwise one of: faces,
    interface_missing, invalid_choice, repeated_choice, simulation, llm_error.
    "sim" fits schemas.result_from_records(); it is None only when solve=False succeeds.

    view: also draw the part and every face choice to workdir/view.png, returned as
    "view_path". Defaults to on when the environment has MECH_LLM_VIEWS=1.

    Bores: cylinder faces with the same axis and radius are one hole stored in several CAD faces
    (bores.py). The agent sees one entry per hole, naming any piece stands for the whole hole,
    and the faces sent to the solver, and kept in "choice", are every piece.
    """
    step = pathlib.Path(step_path)
    workdir = pathlib.Path(workdir) if workdir else step.parent / f"{step.stem}_setup"
    workdir.mkdir(parents=True, exist_ok=True)
    seed = job.seed if seed is None else seed
    view = os.environ.get("MECH_LLM_VIEWS") == "1" if view is None else view
    out = {"design_id": job.design_id, "status": "failed", "reason": None, "stage": "setup",
           "error": None, "choice": None, "attempts": [], "warnings": [], "sim": None,
           "step_path": str(step), "load_force_n": list(job.requirements.load), "view_path": None}

    def finish(status, reason=None, error=None, stage="setup", sim=None):
        out.update(status=status, reason=reason, stage=stage, error=error)
        if sim is None and status == "failed":
            sim = {"status": "failed", "stage": stage, "error": error,
                   "inputs": {"support_faces": [], "load_faces": []}}
        if sim is not None:
            sim = {**sim, "warnings": sim.get("warnings", []) + out["warnings"]}
        out["sim"] = sim
        record = workdir / "setup_record.json"
        out["view_path"] = str(workdir / "view.png") if view else None
        record.write_text(json.dumps(out, indent=2))
        if view:
            t0 = time.perf_counter()
            drawn = visualize.render_record(record)
            ledger.record_tool("view", time.perf_counter() - t0, ok=drawn["ok"])
            if not drawn["ok"]:                  # reported, but it never changes the result
                out.update(view_path=None, view_error=drawn["error"][-500:])
                record.write_text(json.dumps(out, indent=2))
        return out

    with ledger.tags(design_id=job.design_id, round=job.round):
        table = list_faces(step)
        if not table["ok"]:
            return finish("failed", "faces", table["error"], stage="faces")
        faces, members = merge_bores(table["faces"])    # a split bore is one entry
        rep = representatives(members)
        if len(faces) > MAX_FACES:
            return finish("failed", "faces", f"{len(faces)} faces, more than the limit of {MAX_FACES}",
                          stage="faces")

        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user_prompt(job, faces)}]
        budget, k = max_attempts, 0
        asked, tried = set(), []
        last = ("invalid_choice", "no attempts", "setup", None)     # reason, error, stage, sim

        def double_check(kind):
            return max_attempts > 1 and kind not in asked

        while k < budget:
            k += 1
            row = {"attempt": k, "outcome": None, "support_faces": None, "load_faces": None}
            out["attempts"].append(row)
            try:
                reply = llm.complete("setup", messages, profile=profile, temperature=temperature,
                                     seed=None if seed is None else seed + k,
                                     schema=SetupChoice if use_schema else None)
            except Exception as e:
                row["outcome"] = "llm_error"
                return finish("failed", "llm_error", repr(e)[:1500])
            row.update(model=reply.model, seconds=round(reply.seconds, 2),
                       prompt_tokens=reply.input_tokens, completion_tokens=reply.output_tokens,
                       finish_reason=reply.finish_reason)
            (workdir / f"reply{k}.txt").write_text(reply.text)
            messages.append({"role": "assistant", "content": reply.text or "(empty reply)"})
            say = lambda text: messages.append({"role": "user", "content": text})

            try:
                choice = SetupChoice.model_validate(reply.json())
            except ValueError as e:
                row.update(outcome="unreadable", problems=[str(e)[:500]])
                last = ("invalid_choice", f"reply is not in the required form: {str(e)[:1000]}", "setup", None)
                say(f"That reply could not be read: {str(e)[:500]}\nReturn only the JSON object.")
                continue
            if rep:      # the agent may name any piece of a joined bore; it stands for the whole bore
                said = {"support": sorted(choice.support.faces), "load": sorted(choice.load.faces)}
                choice = choice.model_copy(update={
                    role: getattr(choice, role).model_copy(
                        update={"faces": sorted({rep.get(n, n) for n in getattr(choice, role).faces})})
                    for role in ("support", "load")})
                if said != {"support": choice.support.faces, "load": choice.load.faces}:
                    row["agent_said"] = said
            row.update(support_faces=expand(choice.support.faces, members),
                       load_faces=expand(choice.load.faces, members),
                       missing=choice.missing, note=choice.note)

            if choice.missing and not (choice.support.faces and choice.load.faces):
                row["outcome"] = "reported_missing"
                if double_check("missing"):
                    asked.add("missing")
                    budget += 1
                    say("Check the face table once more for the interfaces you reported missing "
                        f"({'; '.join(choice.missing)}). If they are there, give the corrected answer. "
                        "If not, repeat your answer.")
                    continue
                return finish("failed", "interface_missing",
                              "interface not found on the part: " + "; ".join(choice.missing))

            problems = check_choice(choice, faces)
            if problems:
                row.update(outcome="rejected", problems=problems)
                last = ("invalid_choice", "; ".join(problems)[:1500], "setup", None)
                say("The code check rejected that choice:\n- " + "\n- ".join(problems)
                    + "\nReturn the complete corrected JSON object.")
                continue

            doubts = find_doubts(choice, faces)
            if doubts and double_check("doubts"):
                asked.add("doubts")
                budget += 1
                row.update(outcome="queried", problems=[f"{k}: {v}" for k, v in doubts.items()])
                say(doubt_message(doubts))
                continue

            picked = {"support_faces": expand(choice.support.faces, members),
                      "load_faces": expand(choice.load.faces, members)}
            out["choice"] = picked
            out["warnings"] = []
            if choice.missing:
                out["warnings"].append("setup agent also reported missing: " + "; ".join(choice.missing))
            out["warnings"] += doubt_warnings(doubts)
            if not solve:
                row["outcome"] = "accepted"
                return finish("success")
            if picked in tried:
                row["outcome"] = "repeated"
                return finish("failed", "repeated_choice",
                              "the agent repeated a choice that had already failed: " + last[1],
                              stage=last[2], sim=last[3])

            sim = simulate(step, cad_volume_mm3, picked["support_faces"], picked["load_faces"],
                           job.requirements.load, job.requirements.material,
                           support_dofs=tuple(job.support_dofs), fidelity=job.fidelity,
                           workdir=workdir / f"attempt{k}", timeout_s=timeout_s)
            if sim["status"] == "success":
                row["outcome"] = "solved"
                return finish("success", stage=sim["stage"], sim=sim)
            error = str(sim.get("error"))[-1500:]
            row.update(outcome="solve_failed", problems=[f"{sim.get('stage')}: {error}"])
            last = ("simulation", error, sim.get("stage") or "simulate", sim)
            if not fixable_by_setup(sim):
                break
            tried.append(picked)
            say(f"The simulation with those faces failed at stage {sim.get('stage')}:\n{error}\n"
                "Choose again and return the complete JSON object. If your faces are certainly right, "
                "repeat them.")

        reason, error, stage, sim = last
        return finish("failed", reason, error, stage=stage, sim=sim)
