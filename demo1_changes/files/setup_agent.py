"""Setup agent: an LLM picks the support and load faces, code checks the pick, and a
failed solve goes back to the LLM with the error.

    out = run_setup(job, step_path, cad_volume_mm3)
    record = result_from_records(job, design_rec, out["sim"])

The agent chooses face numbers only. The force, material, blocked directions and
mesh fidelity come from the job spec. It never sees an answer key.
"""
import json
import math
import os
import pathlib
import time

import ledger
import llm
import visualize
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
    return "\n".join(f"face {f['face']}: {f['type']}, area {f['area_mm2']}, "
                     f"center {f['center_mm']}, extent {f['extent_mm']}" for f in faces)


def user_prompt(job, faces):
    r = job.requirements
    axes = ", ".join("xyz"[d - 1] for d in job.support_dofs)
    lines = [r.frame,
             f"Interfaces required: {r.interfaces}",
             f"Total load (fx, fy, fz) in N: {tuple(r.load)}",
             f"Support faces will be fixed in: {axes}"]
    if job.setup_prompt:               # planner-written jobs only, so the prompt of other jobs is unchanged
        lines += ["", f"Design idea of this part: {job.intent}",
                  "Notes from the planner (guidance only: if they disagree with the requirements above, the "
                  f"requirements win): {job.setup_prompt}"]
    return "\n".join(lines + ["", "Face table:", face_table(faces)])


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
    chosen = [sorted(f["extent_mm"]) for f in faces if f["face"] in picked and f["type"] == "Cylinder"]
    return sorted(f["face"] for f in faces
                  if f["face"] not in picked and f["type"] == "Cylinder"
                  and any(all(abs(a - b) <= TWIN_TOL_MM for a, b in zip(sorted(f["extent_mm"]), s))
                          for s in chosen))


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
    return ("\n".join(parts)
            + "\nIf your answer is already right, repeat it. Otherwise return the complete corrected JSON object.")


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
class _SetupSession:
    """One run_setup call: the conversation with the model, the record being built, and one method per thing
    that can happen to an answer."""

    def __init__(self, job, step, cad_volume_mm3, workdir, *, max_attempts, profile, temperature, seed, solve,
                 use_schema, timeout_s, view, simulate):
        self.job, self.step, self.cad_volume_mm3 = job, step, cad_volume_mm3
        self.workdir = workdir
        self.max_attempts, self.profile, self.temperature = max_attempts, profile, temperature
        self.seed = job.seed if seed is None else seed
        self.solve, self.use_schema, self.timeout_s, self.simulate = solve, use_schema, timeout_s, simulate
        self.view = os.environ.get("MECH_LLM_VIEWS") == "1" if view is None else view
        self.out = {"design_id": job.design_id, "status": "failed", "reason": None, "stage": "setup",
                    "error": None, "choice": None, "attempts": [], "warnings": [], "sim": None,
                    "step_path": str(step), "load_force_n": list(job.requirements.load), "view_path": None}
        self.faces = []
        self.messages = []
        self.budget = max_attempts       # answers allowed; a double-check adds one
        self.asked = set()               # the double-checks already made
        self.tried = []                  # choices that were solved and failed
        self.last = ("invalid_choice", "no attempts", "setup", None)     # reason, error, stage, sim of the last failure

    # ---- the record ----
    def finish(self, status, reason=None, error=None, stage="setup", sim=None):
        """Save setup_record.json (and the picture, if asked for) and return the record."""
        out = self.out
        out.update(status=status, reason=reason, stage=stage, error=error)
        if sim is None and status == "failed":
            sim = {"status": "failed", "stage": stage, "error": error,
                   "inputs": {"support_faces": [], "load_faces": []}}
        if sim is not None:
            sim = {**sim, "warnings": sim.get("warnings", []) + out["warnings"]}
        out["sim"] = sim
        record = self.workdir / "setup_record.json"
        out["view_path"] = str(self.workdir / "view.png") if self.view else None
        record.write_text(json.dumps(out, indent=2))
        if self.view:
            t0 = time.perf_counter()
            drawn = visualize.render_record(record)
            ledger.record_tool("view", time.perf_counter() - t0, ok=drawn["ok"])
            if not drawn["ok"]:                  # reported, but it never changes the result
                out.update(view_path=None, view_error=drawn["error"][-500:])
                record.write_text(json.dumps(out, indent=2))
        return out

    def finish_last(self):
        """End as a failure with what the last attempt left behind."""
        reason, error, stage, sim = self.last
        return self.finish("failed", reason, error, stage=stage, sim=sim)

    # ---- the conversation ----
    def say(self, text):
        self.messages.append({"role": "user", "content": text})

    def double_check(self, kind):
        """One extra answer, once per kind, and none at all when max_attempts is 1."""
        return self.max_attempts > 1 and kind not in self.asked

    def run(self, list_faces, hint):
        table = list_faces(self.step)
        if not table["ok"]:
            return self.finish("failed", "faces", table["error"], stage="faces")
        self.faces = table["faces"]
        if len(self.faces) > MAX_FACES:
            return self.finish("failed", "faces", f"{len(self.faces)} faces, more than the limit of {MAX_FACES}",
                               stage="faces")
        prompt = user_prompt(self.job, self.faces) + (f"\n\n{hint}" if hint else "")
        self.messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        k = 0
        while k < self.budget:
            k += 1
            done = self.attempt(k)
            if done is not None:
                return done
        return self.finish_last()

    def attempt(self, k):
        """One model answer and what code does with it. Returns the finished record, or None to ask again."""
        row = {"attempt": k, "outcome": None, "support_faces": None, "load_faces": None}
        self.out["attempts"].append(row)
        try:
            reply = llm.complete("setup", self.messages, profile=self.profile, temperature=self.temperature,
                                 seed=None if self.seed is None else self.seed + k,
                                 schema=SetupChoice if self.use_schema else None)
        except Exception as e:
            row["outcome"] = "llm_error"
            return self.finish("failed", "llm_error", repr(e)[:1500])
        row.update(model=reply.model, seconds=round(reply.seconds, 2), prompt_tokens=reply.input_tokens,
                   completion_tokens=reply.output_tokens, finish_reason=reply.finish_reason)
        (self.workdir / f"reply{k}.txt").write_text(reply.text)
        self.messages.append({"role": "assistant", "content": reply.text or "(empty reply)"})

        choice = self._read_choice(reply, row)
        if choice is None:
            return None
        row.update(support_faces=sorted(choice.support.faces), load_faces=sorted(choice.load.faces),
                   missing=choice.missing, note=choice.note)
        if choice.missing and not (choice.support.faces and choice.load.faces):
            return self._on_missing(choice, row)

        problems = check_choice(choice, self.faces)
        if problems:
            row.update(outcome="rejected", problems=problems)
            self.last = ("invalid_choice", "; ".join(problems)[:1500], "setup", None)
            self.say("The code check rejected that choice:\n- " + "\n- ".join(problems)
                     + "\nReturn the complete corrected JSON object.")
            return None

        doubts = find_doubts(choice, self.faces)
        if doubts and self.double_check("doubts"):
            self.asked.add("doubts")
            self.budget += 1
            row.update(outcome="queried", problems=[f"{key}: {v}" for key, v in doubts.items()])
            self.say(doubt_message(doubts))
            return None
        return self._accept(k, row, choice, doubts)

    def _read_choice(self, reply, row):
        """The reply as a SetupChoice, or None (after telling the model) when it cannot be read."""
        try:
            return SetupChoice.model_validate(reply.json())
        except ValueError as e:
            row.update(outcome="unreadable", problems=[str(e)[:500]])
            self.last = ("invalid_choice", f"reply is not in the required form: {str(e)[:1000]}", "setup", None)
            self.say(f"That reply could not be read: {str(e)[:500]}\nReturn only the JSON object.")
            return None

    def _on_missing(self, choice, row):
        """The model says an interface is not on the part: ask once more, then fail with interface_missing."""
        row["outcome"] = "reported_missing"
        if self.double_check("missing"):
            self.asked.add("missing")
            self.budget += 1
            self.say("Check the face table once more for the interfaces you reported missing "
                     f"({'; '.join(choice.missing)}). If they are there, give the corrected answer. "
                     "If not, repeat your answer.")
            return None
        return self.finish("failed", "interface_missing",
                           "interface not found on the part: " + "; ".join(choice.missing))

    def _accept(self, k, row, choice, doubts):
        """The choice passed the code check: keep it, and solve it unless the caller only wants the choice."""
        picked = {"support_faces": sorted(choice.support.faces), "load_faces": sorted(choice.load.faces)}
        self.out["choice"] = picked
        self.out["warnings"] = []
        if choice.missing:
            self.out["warnings"].append("setup agent also reported missing: " + "; ".join(choice.missing))
        self.out["warnings"] += doubt_warnings(doubts)
        if not self.solve:
            row["outcome"] = "accepted"
            return self.finish("success")
        if picked in self.tried:
            row["outcome"] = "repeated"
            return self.finish("failed", "repeated_choice",
                               "the agent repeated a choice that had already failed: " + self.last[1],
                               stage=self.last[2], sim=self.last[3])
        return self._solve(k, row, picked)

    def _solve(self, k, row, picked):
        """Simulate the choice. A failure that another choice could cure goes back to the model."""
        job = self.job
        sim = self.simulate(self.step, self.cad_volume_mm3, picked["support_faces"], picked["load_faces"],
                            job.requirements.load, job.requirements.material,
                            support_dofs=tuple(job.support_dofs), fidelity=job.fidelity,
                            workdir=self.workdir / f"attempt{k}", timeout_s=self.timeout_s)
        if sim["status"] == "success":
            row["outcome"] = "solved"
            return self.finish("success", stage=sim["stage"], sim=sim)
        error = str(sim.get("error"))[-1500:]
        row.update(outcome="solve_failed", problems=[f"{sim.get('stage')}: {error}"])
        self.last = ("simulation", error, sim.get("stage") or "simulate", sim)
        if not fixable_by_setup(sim):
            return self.finish_last()
        self.tried.append(picked)
        self.say(f"The simulation with those faces failed at stage {sim.get('stage')}:\n{error}\n"
                 "Choose again and return the complete JSON object. If your faces are certainly right, "
                 "repeat them.")
        return None


def run_setup(job, step_path, cad_volume_mm3, workdir=None, max_attempts=3, profile=None,
              temperature=0.1, seed=None, solve=True, use_schema=True, timeout_s=300, view=None,
              simulate=run_simulation, list_faces=describe_faces, hint=None):
    """Choose faces for one STEP file and simulate it.

    hint: text added to the end of the first prompt, for a setup redone by a controller after a failure.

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
    """
    step = pathlib.Path(step_path)
    workdir = pathlib.Path(workdir) if workdir else step.parent / f"{step.stem}_setup"
    workdir.mkdir(parents=True, exist_ok=True)
    session = _SetupSession(job, step, cad_volume_mm3, workdir, max_attempts=max_attempts, profile=profile,
                            temperature=temperature, seed=seed, solve=solve, use_schema=use_schema,
                            timeout_s=timeout_s, view=view, simulate=simulate)
    with ledger.tags(design_id=job.design_id, round=job.round):
        return session.run(list_faces, hint)
