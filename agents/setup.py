"""Setup agent: a local model picks the support and load faces of a part, and code checks the pick. Every mode uses it.

    record = run_setup(job, step_path, workdir)

The agent chooses face numbers only; the force, material and blocked directions come from the job. Meshing follows in
stages/launch.py (static, rules, mixed) or setup_llm.py (llm).
"""
import json
import math
import pathlib

from core import loading
from core import llm
from core import runlog
from core.schemas import Strict, load_point_text
from stages import pictures
from stages.prepare import describe_faces

SIZE_TOL_MM = 0.6         # a hole diameter the model gives, against the face's extent
LOAD_POINT_TOL_MM = 5.0   # how far outside the curved load faces the load position may lie
TWIN_TOL_MM = 0.2         # two cylinder faces this close in size count as alike
MAX_FACES = 300           # more than this will not fit the local model's context
LONG_BORE_RATIO = 4.0     # a chosen hole longer than this many diameters is queried; a support that long is refused
FAR_FACTOR = 2.5          # a support farther than this many typical spacings from the others is queried

SYSTEM = loading.prompt("setup", "system")


class FaceGroup(Strict):
    faces: list[int]
    face_type: str
    diameter_mm: float | None = None


class SetupChoice(Strict):
    support: FaceGroup
    load: FaceGroup
    missing: list[str]
    note: str
    long_hole_required: bool = False     # the requirements ask for a whole long hole to be held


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
def off_load_position(faces, load_faces, load_point):
    """Problems when curved load faces do not reach the load position. All chosen load faces are boxed together, so two
    halves of a bore, or two lugs around the position, pass. Flat faces alone are loaded only near the position
    (stages/prepare.py)."""
    chosen = [f for f in faces if f["face"] in set(load_faces) and "bbox_mm" in f]
    if not load_point or all(f["type"] == "Plane" for f in chosen):
        return []
    problems = []
    for i, p in enumerate(load_point):
        if p is None:
            continue
        low, high = min(f["bbox_mm"][i] for f in chosen), max(f["bbox_mm"][i + 3] for f in chosen)
        if not low - LOAD_POINT_TOL_MM <= p <= high + LOAD_POINT_TOL_MM:
            problems.append(f"load: the load position is {'xyz'[i]} = {p:g} mm, but the chosen faces cover "
                            f"{'xyz'[i]} from {low:g} to {high:g} mm")
    return problems


def check_choice(choice, faces, load_point=None):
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
    return problems + off_load_position(faces, choice.load.faces, load_point)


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
                and by_id[n].get("hole_length_mm", max(by_id[n]["extent_mm"])) > LONG_BORE_RATIO * g.diameter_mm}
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
    parts = [loading.fill(loading.prompt("setup", f"doubt_{kind}"), faces=doubts[kind])
             for kind in ("unpicked", "long", "far") if kind in doubts]
    return "\n".join(parts) + "\n" + loading.prompt("setup", "doubt_closing")


def doubt_warnings(doubts):
    names = {"unpicked": "cylinder faces {} look like part of a chosen interface but are unused",
             "long": "chosen holes {} are much longer than their diameter",
             "far": "support faces {} are far from the other supports"}
    return [names[k].format(v) for k, v in doubts.items()]


def fixable_by_setup(stage, error):
    """Could a different face choice cure this failure? Not one of the mesh, which belongs to the geometry."""
    error = str(error)
    if stage == "results":
        return "missing results sections" not in error
    return stage in ("inp", "solve") and "timeout" not in error and "cannot start" not in error


# ---------------- the record ----------------
def new_record(job, step):
    return {"design_id": job.design_id, "status": "failed", "reason": None, "stage": "setup", "error": None,
            "choice": None, "attempts": [], "warnings": [], "sim": None, "step_path": str(step),
            "load_force_n": list(job.requirements.load), "view_path": None}


def save_record(out, workdir, view):
    """Write setup_record.json, and view.png when view is True. A picture that fails is reported in the record only."""
    runlog.write("face_setup", **{k: out[k] for k in ("status", "reason", "error", "choice", "attempts", "warnings",
                                                      "reviews") if k in out})
    path = workdir / "setup_record.json"
    out["view_path"] = str(workdir / "view.png") if view else None
    path.write_text(json.dumps(out, indent=2))
    if view:
        drawn = pictures.render_record(path)
        if not drawn["ok"]:
            out.update(view_path=None, view_error=drawn["error"][-500:])
            path.write_text(json.dumps(out, indent=2))
    return out


# ---------------- the conversation ----------------
class _SetupSession:
    """The conversation of one run_setup call, with one method per thing that can happen to an answer."""

    def __init__(self, job, step, workdir, *, max_attempts, temperature, seed, timeout_s, view):
        self.job, self.step, self.workdir = job, step, workdir
        self.max_attempts, self.temperature = max_attempts, temperature
        self.seed, self.timeout_s, self.view = seed, timeout_s, view
        self.out = new_record(job, step)
        self.faces = []
        self.messages = []
        self.budget = max_attempts       # answers allowed; a double-check adds one
        self.asked = set()               # the double-checks already made
        self.error = "no attempts"       # why the last answer was rejected

    def finish(self, status, reason=None, error=None, stage="setup"):
        self.out.update(status=status, reason=reason, stage=stage, error=error)
        if status == "failed":
            self.out["sim"] = {"status": "failed", "stage": stage, "error": error, "warnings": self.out["warnings"],
                               "inputs": {"support_faces": [], "load_faces": []}}
        return save_record(self.out, self.workdir, self.view)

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
        return self.finish("failed", "invalid_choice", self.error)

    def attempt(self, k):
        """One model answer and what code does with it. Returns the finished record, or None to ask again."""
        row = {"attempt": k, "outcome": None, "support_faces": None, "load_faces": None}
        self.out["attempts"].append(row)
        try:
            reply = llm.complete("setup", self.messages, temperature=self.temperature,
                                 seed=None if self.seed is None else self.seed + k,
                                 schema=SetupChoice, timeout_s=self.timeout_s)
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

        problems = check_choice(choice, self.faces, self.job.requirements.load_point)
        if problems:
            row.update(outcome="rejected", problems=problems)
            self.error = "; ".join(problems)[:1500]
            self.say(loading.fill(loading.prompt("setup", "rejected_by_code"), problems="\n- ".join(problems)))
            return None

        doubts = find_doubts(choice, self.faces)
        if doubts and self.double_check("doubts"):
            self.asked.add("doubts")
            self.budget += 1
            row.update(outcome="queried", problems=[f"{key}: {v}" for key, v in doubts.items()])
            self.say(doubt_message(doubts))
            return None
        long = set(doubts.get("long", [])) & set(choice.support.faces)
        if long and not choice.long_hole_required:      # the part looks much too stiff: it has to change
            row["outcome"] = "long_support"
            length = max(f.get("hole_length_mm", max(f["extent_mm"])) for f in self.faces if f["face"] in long)
            return self.finish("failed", "long_bore", loading.fill(loading.prompt("builder", "why_long_support"),
                               length=f"{length:g}", diameter=f"{choice.support.diameter_mm:g}"))
        if not all(f.get("full_ends", True) for f in self.faces if f["face"] in choice.support.faces):
            row["outcome"] = "cut_hole"                 # an end of a held hole is not a full circle
            return self.finish("failed", "cut_hole", loading.fill(loading.prompt("builder", "why_cut_hole"),
                               diameter=f"{choice.support.diameter_mm:g}"))
        return self._accept(row, choice, doubts)

    def _read_choice(self, reply, row):
        """The reply as a SetupChoice, or None (after telling the model) when it cannot be read."""
        try:
            return SetupChoice.model_validate(reply.json())
        except ValueError as e:
            row.update(outcome="unreadable", problems=[str(e)[:500]])
            self.error = f"reply is not in the required form: {str(e)[:1000]}"
            self.say(loading.fill(loading.prompt("setup", "unreadable_reply"), error=str(e)[:500]))
            return None

    def _on_missing(self, choice, row):
        """The model says an interface is not on the part: ask once more, then fail with interface_missing."""
        row["outcome"] = "reported_missing"
        if self.double_check("missing"):
            self.asked.add("missing")
            self.budget += 1
            self.say(loading.fill(loading.prompt("setup", "check_missing"), missing="; ".join(choice.missing)))
            return None
        return self.finish("failed", "interface_missing",
                           "interface not found on the part: " + "; ".join(choice.missing))

    def _accept(self, row, choice, doubts):
        picked = {"support_faces": sorted(choice.support.faces), "load_faces": sorted(choice.load.faces)}
        self.out["choice"] = picked
        self.out["warnings"] = []
        if choice.missing:
            self.out["warnings"].append("setup agent also reported missing: " + "; ".join(choice.missing))
        self.out["warnings"] += doubt_warnings(doubts)
        row["outcome"] = "accepted"
        return self.finish("success")


def run_setup(job, step_path, workdir, *, max_attempts=1, temperature=0.1, seed=None, timeout_s=300,
              view=False, list_faces=describe_faces, hint=None):
    """Choose the support and load faces of one STEP file.

    max_attempts counts the model's answers. A request to double-check (a missing interface, or doubts about the
    choice) adds one answer, once each, and is skipped when max_attempts is 1. hint: added to the first prompt.

    Returns {"status", "reason", "stage", "error", "choice", "attempts", "warnings", "sim", "view_path", ...}. reason is
    None on success, else faces, interface_missing, invalid_choice, long_bore, cut_hole or llm_error. "sim" is a
    failed simulation record for schemas.result_from_records(), or None on success."""
    workdir = pathlib.Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    session = _SetupSession(job, step_path, workdir, max_attempts=max_attempts,
                            temperature=temperature, seed=job.seed if seed is None else seed, timeout_s=timeout_s, view=view)
    return session.run(list_faces, hint)
