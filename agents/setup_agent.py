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
from typing import Literal

from agents.cad_check import image_block
from core import llm
from core import runlog
from core import stopper
from ui import visualize
from stages.tools import describe_faces
from core import checks
from core import prompt_files
from core.schemas import Strict, load_point_text
from stages.mesh_tool import measure
from stages.sim_job import LOAD_PATCH_RADIUS_MM, build_deck, hole_diameter_mm, run_simulation, save_prepared

_CHECKS = checks.load("setup_agent")
SIZE_TOL_MM = _CHECKS["size_tol_mm"]      # a declared hole diameter against a face's extent
TWIN_TOL_MM = _CHECKS["twin_tol_mm"]      # two cylinder faces this close in size count as alike
MAX_FACES = _CHECKS["max_faces"]        # more than this will not fit the local model's context
LONG_BORE_RATIO = _CHECKS["long_bore_ratio"]  # a chosen hole longer than this many diameters is queried
FAR_FACTOR = _CHECKS["far_factor"]       # a support farther than this many typical spacings from the others is queried

SYSTEM = prompt_files.get("setup", "system")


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
    if r.load_point:
        lines.insert(-1, f"Load position in mm: {load_point_text(r.load_point)}")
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
    parts = [prompt_files.fill(prompt_files.get("setup", f"doubt_{kind}"), faces=doubts[kind])
             for kind in ("unpicked", "long", "far") if kind in doubts]
    return "\n".join(parts) + "\n" + prompt_files.get("setup", "doubt_closing")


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
        runlog.write("face_setup", status=status, reason=reason, error=error, choice=out["choice"],
                     attempts=out["attempts"], warnings=out["warnings"])
        record = self.workdir / "setup_record.json"
        out["view_path"] = str(self.workdir / "view.png") if self.view else None
        record.write_text(json.dumps(out, indent=2))
        if self.view:
            drawn = visualize.render_record(record)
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
                                 schema=SetupChoice if self.use_schema else None, timeout_s=self.timeout_s)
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
            self.say(prompt_files.fill(prompt_files.get("setup", "rejected_by_code"), problems="\n- ".join(problems)))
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
            self.say(prompt_files.fill(prompt_files.get("setup", "unreadable_reply"), error=str(e)[:500]))
            return None

    def _on_missing(self, choice, row):
        """The model says an interface is not on the part: ask once more, then fail with interface_missing."""
        row["outcome"] = "reported_missing"
        if self.double_check("missing"):
            self.asked.add("missing")
            self.budget += 1
            self.say(prompt_files.fill(prompt_files.get("setup", "check_missing"), missing="; ".join(choice.missing)))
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
                            workdir=self.workdir / f"attempt{k}", timeout_s=self.timeout_s,
                            load_point=job.requirements.load_point)
        if sim["status"] == "success":
            row["outcome"] = "solved"
            return self.finish("success", stage=sim["stage"], sim=sim)
        error = str(sim.get("error"))[-1500:]
        row.update(outcome="solve_failed", problems=[f"{sim.get('stage')}: {error}"])
        self.last = ("simulation", error, sim.get("stage") or "simulate", sim)
        if not fixable_by_setup(sim):
            return self.finish_last()
        self.tried.append(picked)
        self.say(prompt_files.fill(prompt_files.get("setup", "solve_failed"), stage=sim.get("stage"), error=error))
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
    return session.run(list_faces, hint)


# ---------------- a setup that is checked and prepared (setup_prepares in settings/modes.csv) ----------------
# The setup agent above picks the faces. The setup_check model then judges the pick and sets the mesh, code meshes
# and writes the input deck, and the model judges that. Code keeps the numbers inside their ranges, stops the loops
# and refuses only what cannot be solved at all. Nothing is solved here.
RANGES = checks.load("setup_check")
MESH_NUMBERS = ("elements_across", "node_budget", "size_floor_mm")
POOR_QUALITY, MOVED_LIMIT = 0.05, 0.25      # used only when the model gives no answer about a mesh


class FaceCheck(Strict):
    action: Literal["accept", "repick", "redesign"]
    elements_across: float | None = None
    node_budget: int | None = None
    size_floor_mm: float | None = None
    stress_radius_mm: float | None = None
    why: str = ""


class MeshCheck(Strict):
    action: Literal["accept", "remesh", "repick_faces", "redesign"]
    elements_across: float | None = None
    node_budget: int | None = None
    size_floor_mm: float | None = None
    why: str = ""


def radius_range(faces, support_faces):
    """[low, high] in mm of the distance from the supports inside which stress may be ignored."""
    chosen = set(support_faces)
    d = [hole_diameter_mm(f) for f in faces if f["face"] in chosen and f["type"] == "Cylinder"]
    if not d:
        return list(RANGES["stress_radius_flat_mm"])
    return [round(k * max(d) / 2, 3) for k in RANGES["stress_radius_hole_factor"]]


def _within(name, value, low, high, warnings):
    out = min(max(value, low), high)
    if out != value:
        warnings.append(f"{name} {value:g} was outside {low:g} to {high:g}: {out:g} used")
    return out


def _sees_pictures(profile):
    return llm.config()["backends"][llm.role_settings("setup_check", profile)["backend"]]["type"] == "anthropic"


class _Ended(Exception):
    """The checked setup is over without a deck to solve."""

    def __init__(self, reason, error, stage="setup", sim=None):
        super().__init__(error)
        self.reason, self.error, self.stage, self.sim = reason, str(error)[:1500], stage, sim


class _Repick(Exception):
    """The check sent the face choice back."""


class _CheckedSetup:
    def __init__(self, job, step, cad_volume_mm3, workdir, *, radius_file, max_attempts, profile, temperature, seed,
                 use_schema, timeout_s, view, max_nodes, asked, list_faces, hint):
        self.job, self.step, self.cad_volume_mm3, self.workdir = job, step, cad_volume_mm3, workdir
        self.radius_file = pathlib.Path(radius_file)
        self.max_attempts, self.profile, self.temperature, self.seed = max_attempts, profile, temperature, seed
        self.use_schema, self.timeout_s, self.max_nodes = use_schema, timeout_s, max_nodes
        self.view = os.environ.get("MECH_LLM_VIEWS") == "1" if view is None else view
        self.asked = {k: v for k, v in asked.items() if v is not None}      # mesh numbers the controller set
        self.list_faces, self.hint = list_faces, hint
        self.out = {"design_id": job.design_id, "status": "failed", "reason": None, "stage": "setup",
                    "error": None, "choice": None, "attempts": [], "warnings": [], "sim": None,
                    "step_path": str(step), "load_force_n": list(job.requirements.load), "view_path": None,
                    "reviews": [], "mesh": {}, "redesign": False}
        self.faces, self.rejected, self.picks, self.decks = [], [], 0, 0
        self.pick_warnings = []          # the doubts about the current pick: dropped when the faces are chosen again
        self.repicks_left, self.remeshes_left = RANGES["face_repicks"], RANGES["remeshes"]

    # ---- the whole setup ----
    def run(self, choice):
        try:
            table = self.list_faces(self.step)
            if not table["ok"]:
                raise _Ended("faces", table["error"], "faces")
            self.faces = table["faces"]
            if choice is None:
                self._choose_and_prepare()
            else:                                   # a re-solve: these faces, another mesh
                self.out["choice"] = choice
                self.out["attempts"].append({"attempt": 1, "outcome": "kept", **choice})
                self._prepare(choice, self._numbers({}), self._radius(choice, None), fixed=True)
        except _Ended as e:
            return self._finish("failed", e.reason, e.error, e.stage, e.sim)
        return self._finish("success")

    def _choose_and_prepare(self):
        hint = self.hint
        while True:
            picked = self._pick(hint)
            try:
                review = self._check_faces(picked)
                if review is not None and review.action == "redesign":
                    self.out["redesign"] = True
                    raise _Ended("redesign", "the check says only another part can cure this: " + review.why)
                if review is not None and review.action == "repick":
                    raise _Repick(review.why)
                given = review.model_dump() if review is not None else {}
                radius = self._radius(picked, given.get("stress_radius_mm"))
                return self._prepare(picked, self._numbers(given), radius, fixed=False)
            except _Repick as e:
                why = str(e)
                if self.repicks_left <= 0:
                    raise _Ended("face_review", "the check rejected the faces again: " + why) from None
                self.repicks_left -= 1
                self.rejected.append(picked)
                again = prompt_files.fill(prompt_files.get("setup", "repick_hint"), support=picked["support_faces"],
                                          load=picked["load_faces"], why=why[:800])
                hint = f"{self.hint}\n\n{again}" if self.hint else again

    def _pick(self, hint):
        """The setup agent's face choice, through the same conversation and code checks as run_setup."""
        self.picks += 1
        out = run_setup(self.job, self.step, self.cad_volume_mm3, workdir=self.workdir / f"pick{self.picks}",
                        max_attempts=self.max_attempts, profile=self.profile, temperature=self.temperature,
                        seed=None if self.seed is None else self.seed + 100 * (self.picks - 1), solve=False,
                        use_schema=self.use_schema, timeout_s=self.timeout_s, view=False,
                        list_faces=self.list_faces, hint=hint)
        for a in out["attempts"]:
            self.out["attempts"].append({**a, "attempt": len(self.out["attempts"]) + 1})
        if out["status"] != "success":
            raise _Ended(out["reason"], out["error"], out["stage"])
        picked = out["choice"]
        self.out["choice"] = picked
        self.out["warnings"] = [w for w in self.out["warnings"] if w not in self.pick_warnings] + out["warnings"]
        self.pick_warnings = list(out["warnings"])
        if picked in self.rejected:
            raise _Ended("face_review", "the setup agent chose faces the check had rejected")
        return picked

    # ---- the numbers ----
    def _numbers(self, given):
        """The three mesh numbers: the controller's where it set them, else the check's, else the defaults, each
        inside its range."""
        out = {}
        for name in MESH_NUMBERS:
            value = self.asked.get(name, given.get(name))
            if value is None:
                value = RANGES["defaults"][name]
            out[name] = _within(name, value, *RANGES[name], self.out["warnings"])
        out["node_budget"] = int(out["node_budget"])
        return out

    def _radius_key(self, picked):
        return json.dumps([picked["support_faces"], picked["load_faces"]])

    def _radius(self, picked, given):
        """The stress-exclusion radius of these faces on this design. The first one used is kept (radius_file), so
        that it is never chosen again after a stress result was seen."""
        try:
            kept = json.loads(self.radius_file.read_text()).get(self._radius_key(picked))
        except (OSError, ValueError):
            kept = None
        if kept is not None:
            if given is not None and abs(given - kept) > 1e-6:
                self.out["warnings"].append(f"stress radius {kept:g} mm kept from the earlier solve of these faces")
            return kept
        if given is None:
            return None                     # sim_job's own rule
        return _within("stress_radius_mm", given, *radius_range(self.faces, picked["support_faces"]),
                       self.out["warnings"])

    def _keep_radius(self, picked, radius):
        try:
            data = json.loads(self.radius_file.read_text())
        except (OSError, ValueError):
            data = {}
        data[self._radius_key(picked)] = radius
        self.radius_file.write_text(json.dumps(data))

    # ---- the model ----
    def _prompt(self, name, **slots):
        lo_hi = {"elements": RANGES["elements_across"], "nodes": RANGES["node_budget"],
                 "floor": RANGES["size_floor_mm"]}
        for key, (low, high) in lo_hi.items():
            slots.update({f"{key}_low": f"{low:g}" if key != "nodes" else f"{low:,}",
                          f"{key}_high": f"{high:g}" if key != "nodes" else f"{high:,}"})
        slots["patch_radius"] = f"{LOAD_PATCH_RADIUS_MM:g}"
        return prompt_files.fill(prompt_files.get("setup", name), **slots)

    def _ask(self, tag, system, content, schema):
        """The model's answer, or None when there is no usable one (noted as a warning)."""
        try:
            reply = llm.complete("setup_check", [{"role": "system", "content": system},
                                                 {"role": "user", "content": content}],
                                 profile=self.profile, schema=schema if self.use_schema else None,
                                 timeout_s=self.timeout_s)
            (self.workdir / f"{tag}.txt").write_text(reply.text)
            answer = schema.model_validate(reply.json())
        except stopper.Stopped:
            raise
        except Exception as e:
            self.out["warnings"].append(f"{tag}: no usable answer, code used its own rules "
                                        f"({type(e).__name__}: {str(e)[:200]})")
            return None
        self.out["reviews"].append({"check": tag, **answer.model_dump(exclude_none=True)})
        return answer

    def _brief(self, picked):
        lines = [user_prompt(self.job, self.faces), "",
                 f"Chosen: support faces {picked['support_faces']}, load faces {picked['load_faces']}"]
        if self.out["warnings"]:
            lines.append("Code noticed: " + "; ".join(self.out["warnings"]))
        return lines

    def _check_faces(self, picked):
        lines = self._brief(picked)
        m = measure(self.step, self.timeout_s)
        if m["ok"]:
            x, y, z = m["bbox_mm"]
            lines.append(f"Part: {x:g} x {y:g} x {z:g} mm, volume {m['volume_mm3']:,.0f} mm3, shortest edge "
                         f"{m['shortest_edge_mm']:.3g} mm")
        if self.asked:
            lines.append(f"The controller set these mesh numbers, which are used as given: {self.asked}")
        if self.hint:
            lines += ["", self.hint]
        low, high = radius_range(self.faces, picked["support_faces"])
        system = self._prompt("face_check", radius_low=f"{low:g}", radius_high=f"{high:g}")
        content = "\n".join(lines)
        if _sees_pictures(self.profile):
            picture = self.workdir / f"check{self.picks}.png"
            drawn = visualize.render(self.step, picture, picked["support_faces"], picked["load_faces"],
                                     self.job.requirements.load)
            if drawn["ok"]:
                content = [{"type": "text", "text": content + "\n\n"
                            + prompt_files.get("setup", "face_check_picture")}, image_block(picture)]
            else:
                self.out["warnings"].append("the check had no picture: " + str(drawn["error"])[-200:])
        return self._ask(f"face_check{self.picks}", system, content, FaceCheck)

    # ---- mesh and input deck ----
    def _build(self, picked, numbers, radius):
        self.decks += 1
        folder = self.workdir / f"mesh{self.decks}"
        record, mat = build_deck(self.step, self.cad_volume_mm3, picked["support_faces"], picked["load_faces"],
                                 self.job.requirements.load, self.job.requirements.material,
                                 tuple(self.job.support_dofs), folder, timeout_s=self.timeout_s,
                                 max_nodes=self.max_nodes, singular_radius_mm=radius,
                                 load_point=self.job.requirements.load_point, **numbers)
        return folder, record, mat

    def _report(self, picked, numbers, record, fixed):
        mesh, deck = record.get("mesh") or {}, record.get("inp") or {}
        lines = self._brief(picked)
        if fixed and self.hint:
            lines += ["", self.hint]
        lines += ["", f"Mesh settings used: {numbers}"]
        keys = ("n_nodes", "n_tets", "sicn_min", "sicn_mean", "n_inverted", "volume_err", "size_max_mm",
                "size_budget_mm", "shortest_edge_mm", "shortest_edge_at_mm", "mesh_s")
        lines.append("Mesh report: " + json.dumps({k: mesh[k] for k in keys if k in mesh}))
        if "load_center_mm" in deck:
            lines.append(f"The force acts on {deck['load_area_mm2']:.0f} mm2 of the load faces, centred at "
                         f"{deck['load_center_mm']}")
        if "load_moved_fraction" in deck:
            lines.append(f"Share of the load area moved off nodes shared with a support: "
                         f"{deck['load_moved_fraction']:.1%}")
        if record["stage"]:
            lines.append(f"This mesh cannot be solved. It failed at {record['stage']}: {str(record['error'])[-800:]}")
        lines.append(f"Other meshes you may still ask for: {self.remeshes_left}.")
        lines.append("The faces are those of a solved design and cannot change." if fixed else
                     f"Times the faces may still be chosen again: {self.repicks_left}.")
        return "\n".join(lines)

    def _prepare(self, picked, numbers, radius, *, fixed):
        """Mesh and write the deck until the model accepts one or no other mesh is allowed."""
        good, tried = None, []
        while True:
            tried.append(numbers)
            folder, record, mat = self._build(picked, numbers, radius)
            built = record["stage"] is None
            if built:
                good = (folder, record, mat)
            review = self._ask(f"mesh_check{self.decks}", self._prompt("mesh_check"),
                               self._report(picked, numbers, record, fixed), MeshCheck)
            if review is None:
                return self._by_rules(picked, folder, record, mat)
            if review.action == "redesign":
                self.out["redesign"] = True
                raise _Ended("redesign", "the check says only another part can cure this: " + review.why)
            if review.action == "repick_faces":
                if fixed:
                    raise _Ended("simulation", "the check asked for other faces, which a re-solve cannot change: "
                                 + review.why, "inp", record)
                raise _Repick(review.why)
            if review.action == "accept":
                if not built:
                    raise _Ended("simulation", record["error"], record["stage"], record)
                return self._take(picked, folder, record, mat)
            new = {**numbers, **{k: v for k, v in review.model_dump().items() if k in numbers and v is not None}}
            new = {k: _within(k, v, *RANGES[k], self.out["warnings"]) for k, v in new.items()}
            new["node_budget"] = int(new["node_budget"])
            if self.remeshes_left <= 0 or new in tried:
                if good is None:
                    raise _Ended("simulation", record["error"], record["stage"], record)
                self.out["warnings"].append("the check asked for another mesh and none was left: the last mesh that "
                                            "could be solved is used (" + review.why + ")")
                return self._take(picked, *good)
            self.remeshes_left -= 1
            numbers = new

    def _by_rules(self, picked, folder, record, mat):
        """No answer about this mesh: the rules of an unchecked setup."""
        if record["stage"]:
            raise _Ended("simulation", record["error"], record["stage"], record)
        quality, moved = record["mesh"]["sicn_min"], record["inp"]["load_moved_fraction"]
        if quality < POOR_QUALITY:
            record.update(stage="mesh", error=f"worst element quality {quality:.3f} < {POOR_QUALITY}")
        elif moved > MOVED_LIMIT:
            record.update(stage="inp", error=f"{moved:.0%} of the load area touches the supports; "
                                             "choose load faces away from the supports")
        if record["stage"]:
            raise _Ended("simulation", record["error"], record["stage"], record)
        return self._take(picked, folder, record, mat)

    def _take(self, picked, folder, record, mat):
        """This deck is the one the solve takes."""
        quality, moved = record["mesh"]["sicn_min"], record["inp"]["load_moved_fraction"]
        if quality < POOR_QUALITY:
            self.out["warnings"].append(f"solved with worst element quality {quality:.3f}")
        if moved > MOVED_LIMIT:
            self.out["warnings"].append(f"solved with {moved:.0%} of the load area moved off the supports")
        save_prepared(self.workdir, folder, record, mat, self.cad_volume_mm3)
        self._keep_radius(picked, record["inputs"]["singular_radius_mm"])
        self.out["mesh"] = record["mesh"]

    # ---- the record ----
    def _finish(self, status, reason=None, error=None, stage="setup", sim=None):
        out = self.out
        out.update(status=status, reason=reason, stage=stage, error=error)
        if status == "failed":
            if sim is None:
                sim = {"status": "failed", "stage": stage, "error": error,
                       "inputs": out["choice"] or {"support_faces": [], "load_faces": []}}
            else:
                self.out["mesh"] = sim.get("mesh") or {}
                sim = {**sim, "status": "failed", "stage": stage, "error": error}
            out["sim"] = {**sim, "warnings": sim.get("warnings", []) + out["warnings"]}
        runlog.write("face_setup", status=status, reason=reason, error=error, choice=out["choice"],
                     attempts=out["attempts"], warnings=out["warnings"], reviews=out["reviews"])
        record = self.workdir / "setup_record.json"
        out["view_path"] = str(self.workdir / "view.png") if self.view else None
        record.write_text(json.dumps(out, indent=2))
        if self.view:
            drawn = visualize.render_record(record)
            if not drawn["ok"]:
                out.update(view_path=None, view_error=drawn["error"][-500:])
                record.write_text(json.dumps(out, indent=2))
        return out


def run_checked_setup(job, step_path, cad_volume_mm3, workdir, *, radius_file, choice=None, max_attempts=2,
                      profile=None, temperature=0.1, seed=None, use_schema=True, timeout_s=300, view=None,
                      max_nodes=None, mesh_numbers=None, list_faces=describe_faces, hint=None):
    """Choose faces, have them checked, mesh the part and write its input deck in workdir, ready for
    sim_job.solve_prepared. choice: keep these faces and only mesh again. mesh_numbers: those of MESH_NUMBERS the
    controller set. radius_file: where the design's stress-exclusion radius is kept per face choice.

    Returns run_setup's record plus "reviews", "mesh" and "redesign". reason may also be face_review or redesign, or
    simulation with stage mesh or inp."""
    step, workdir = pathlib.Path(step_path), pathlib.Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    session = _CheckedSetup(job, step, cad_volume_mm3, workdir, radius_file=radius_file, max_attempts=max_attempts,
                            profile=profile, temperature=temperature, seed=job.seed if seed is None else seed,
                            use_schema=use_schema, timeout_s=timeout_s, view=view, max_nodes=max_nodes,
                            asked=mesh_numbers or {}, list_faces=list_faces, hint=hint)
    return session.run(choice)
