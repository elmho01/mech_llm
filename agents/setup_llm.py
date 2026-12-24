"""Setup in llm mode: a cloud model (role setup_check) checks the faces the setup agent picked, sets the mesh, and
judges the mesh and input deck.

    record = run_checked_setup(job, step_path, volume, workdir, radius_file=...)

Code keeps the numbers inside the ranges below, stops the loops, and refuses only what cannot be solved at all. When the
model gives no usable answer the rules of the other modes apply. Nothing is solved here.
"""
import json
import pathlib
from typing import Literal

from agents.cad_review import image_block
from agents.setup import new_record, run_setup, save_record, user_prompt
from core import loading
from core import llm
from core import processes
from core.schemas import Strict
from stages import pictures
from stages.prepare import (LOAD_PATCH_RADIUS_MM, MAX_LOAD_MOVED, MIN_QUALITY, describe_faces, measure, prepare_deck,
                            save_prepared, support_hole_radius)

FACE_REPICKS = 1                            # how often the check may send the faces back in one setup
REMESHES = 2                                # how often it may ask for another mesh
MESH_RANGES = {"elements_across": (2.0, 4.0), "node_budget": (150_000, 1_600_000), "size_floor_mm": (0.25, 2.0)}
MESH_DEFAULTS = {"elements_across": 2.0, "node_budget": 150_000, "size_floor_mm": 0.5}    # when it gives no number
MESH_NUMBERS = tuple(MESH_RANGES)
RADIUS_HOLE_FACTOR = (1.0, 2.0)             # the ignored distance from a support hole, as a multiple of its radius
RADIUS_FLAT_MM = (2.0, 4.0)                 # the same distance when no support is a hole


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
    hole = support_hole_radius(faces, support_faces)
    if hole is None:
        return list(RADIUS_FLAT_MM)
    return [round(k * hole, 3) for k in RADIUS_HOLE_FACTOR]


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
    """One run_checked_setup call. picking: options for run_setup."""

    def __init__(self, job, step, cad_volume_mm3, workdir, *, radius_file, seed, view, max_nodes, mesh_numbers,
                 list_faces, hint, **picking):
        self.job, self.step, self.cad_volume_mm3, self.workdir = job, step, cad_volume_mm3, workdir
        self.radius_file, self.seed, self.view, self.max_nodes = radius_file, seed, view, max_nodes
        self.asked = {k: v for k, v in mesh_numbers.items() if v is not None}      # those the controller set
        self.list_faces, self.hint, self.picking = list_faces, hint, picking
        self.profile, self.timeout_s = picking["profile"], picking["timeout_s"]
        self.out = {**new_record(job, step), "reviews": [], "mesh": {}, "redesign": False}
        self.faces, self.rejected, self.picks, self.decks = [], [], 0, 0
        self.pick_warnings = []          # the doubts about the current pick: dropped when the faces are chosen again
        self.repicks_left, self.remeshes_left = FACE_REPICKS, REMESHES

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
                again = loading.fill(loading.prompt("setup", "repick_hint"), support=picked["support_faces"],
                                     load=picked["load_faces"], why=why[:800])
                hint = f"{self.hint}\n\n{again}" if self.hint else again

    def _pick(self, hint):
        """The setup agent's face choice, through the same conversation and code checks as run_setup."""
        self.picks += 1
        out = run_setup(self.job, self.step, self.workdir / f"pick{self.picks}",
                        seed=None if self.seed is None else self.seed + 100 * (self.picks - 1),
                        list_faces=self.list_faces, hint=hint, **self.picking)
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
                value = MESH_DEFAULTS[name]
            out[name] = _within(name, value, *MESH_RANGES[name], self.out["warnings"])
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
            return None                     # prepare_deck's own rule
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
        for slot, key in (("elements", "elements_across"), ("nodes", "node_budget"), ("floor", "size_floor_mm")):
            low, high = MESH_RANGES[key]
            style = "," if key == "node_budget" else "g"
            slots.update({f"{slot}_low": format(low, style), f"{slot}_high": format(high, style)})
        slots["patch_radius"] = f"{LOAD_PATCH_RADIUS_MM:g}"
        return loading.fill(loading.prompt("setup", name), **slots)

    def _ask(self, tag, system, content, schema):
        """The model's answer, or None when there is no usable one (noted as a warning)."""
        try:
            reply = llm.complete("setup_check", [{"role": "system", "content": system},
                                                 {"role": "user", "content": content}],
                                 profile=self.profile, schema=schema, timeout_s=self.timeout_s)
            (self.workdir / f"{tag}.txt").write_text(reply.text)
            answer = schema.model_validate(reply.json())
        except processes.Stopped:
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
            drawn = pictures.render(self.step, picture, picked["support_faces"], picked["load_faces"],
                                     self.job.requirements.load)
            if drawn["ok"]:
                content = [{"type": "text", "text": content + "\n\n"
                            + loading.prompt("setup", "face_check_picture")}, image_block(picture)]
            else:
                self.out["warnings"].append("the check had no picture: " + str(drawn["error"])[-200:])
        return self._ask(f"face_check{self.picks}", system, content, FaceCheck)

    # ---- mesh and input deck ----
    def _build(self, picked, numbers, radius):
        self.decks += 1
        folder = self.workdir / f"mesh{self.decks}"
        record = prepare_deck(self.job, self.step, self.cad_volume_mm3, self.faces, picked, folder, **numbers,
                              min_quality=0, max_load_moved=None,           # the model judges both
                              max_nodes=self.max_nodes, stress_radius_mm=radius, timeout_s=self.timeout_s)
        return folder, record

    def _report(self, picked, numbers, record, fixed):
        mesh, deck = record["mesh"], record["inp"] or {}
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
            folder, record = self._build(picked, numbers, radius)
            built = record["stage"] is None
            if built:
                good = (folder, record)
            review = self._ask(f"mesh_check{self.decks}", self._prompt("mesh_check"),
                               self._report(picked, numbers, record, fixed), MeshCheck)
            if review is None:
                return self._by_rules(picked, folder, record)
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
                return self._take(picked, folder, record)
            new = {**numbers, **{k: v for k, v in review.model_dump().items() if k in numbers and v is not None}}
            new = {k: _within(k, v, *MESH_RANGES[k], self.out["warnings"]) for k, v in new.items()}
            new["node_budget"] = int(new["node_budget"])
            if self.remeshes_left <= 0 or new in tried:
                if good is None:
                    raise _Ended("simulation", record["error"], record["stage"], record)
                self.out["warnings"].append("the check asked for another mesh and none was left: the last mesh that "
                                            "could be solved is used (" + review.why + ")")
                return self._take(picked, *good)
            self.remeshes_left -= 1
            numbers = new

    def _by_rules(self, picked, folder, record):
        """No answer about this mesh: the rules of an unchecked setup."""
        if record["stage"]:
            raise _Ended("simulation", record["error"], record["stage"], record)
        quality, moved = record["mesh"]["sicn_min"], record["inp"]["load_moved_fraction"]
        if quality < MIN_QUALITY:
            record.update(stage="mesh", error=f"worst element quality {quality:.3f} < {MIN_QUALITY}")
        elif moved > MAX_LOAD_MOVED:
            record.update(stage="inp", error=f"{moved:.0%} of the load area touches the supports; "
                                             "choose load faces away from the supports")
        if record["stage"]:
            raise _Ended("simulation", record["error"], record["stage"], record)
        return self._take(picked, folder, record)

    def _take(self, picked, folder, record):
        """This deck is the one the solve takes."""
        quality, moved = record["mesh"]["sicn_min"], record["inp"]["load_moved_fraction"]
        if quality < MIN_QUALITY:
            self.out["warnings"].append(f"solved with worst element quality {quality:.3f}")
        if moved > MAX_LOAD_MOVED:
            self.out["warnings"].append(f"solved with {moved:.0%} of the load area moved off the supports")
        save_prepared(self.workdir, folder, record, self.cad_volume_mm3)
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
        return save_record(out, self.workdir, self.view)


def run_checked_setup(job, step_path, cad_volume_mm3, workdir, *, radius_file, choice=None, max_attempts=2,
                      profile=None, temperature=0.1, seed=None, timeout_s=300, view=False, max_nodes=None,
                      mesh_numbers=None, list_faces=describe_faces, hint=None):
    """Choose faces, have them checked, mesh the part and write its input deck in workdir, ready for solve.solve_deck.

    choice: keep these faces and only mesh again. mesh_numbers: those of MESH_NUMBERS the controller set.
    radius_file: where the design's stress-exclusion radius is kept per face choice.

    Returns run_setup's record plus "reviews", "mesh" and "redesign". reason may also be face_review or redesign, or
    simulation with stage mesh or inp."""
    workdir = pathlib.Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    session = _CheckedSetup(job, pathlib.Path(step_path), cad_volume_mm3, workdir,
                            radius_file=pathlib.Path(radius_file), seed=job.seed if seed is None else seed, view=view, max_nodes=max_nodes,
                            mesh_numbers=mesh_numbers or {}, list_faces=list_faces, hint=hint,
                            max_attempts=max_attempts, profile=profile, temperature=temperature, timeout_s=timeout_s)
    return session.run(choice)
