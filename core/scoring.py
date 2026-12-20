"""Scoring in code (pure Python, standard library only).

What it does
  1. Metrics against limits: one violation per limit, per design (check_limits).
  2. Constrained Pareto sort: feasible designs rank above infeasible ones,
     infeasible ones are ordered by total violation (sort_fronts, score_designs).
  3. The margin score of each feasible design (margin_score, score_designs). This is the score that
     orders designs: weight times (1 - value / limit), summed over the mass and displacement
     objectives; higher is better. Safety factor is a limit only and adds no term. The weighted
     Tchebycheff score is still computed and kept on each entry, but it no longer orders anything.
  4. Hypervolume of the feasible front (hypervolume, front_hypervolume).

Conventions
  - Limits and objectives are written in the metric's own units. Inside the
    Pareto and hypervolume code every objective is turned into "smaller is
    better" (a max-objective is negated). Vectors named *_min are in that form.
  - A design is "scored" when its status is "success" and every metric that a
    limit or objective needs is a finite number. Anything else (failed,
    cancelled, a missing metric) is "unscored": it gets no front, no rank and
    sorts after every scored design.
  - A success record only means the simulation ran. Feasible means it also
    meets every limit.

Which settings are scored, their weights and the limits can be kept in one JSON
file (scoring_config.json, load_config).

Nothing here reads files (apart from that optional config) or calls a model. The controller builds its "metrics
against limits" snapshot from check_limits().
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

TOL = 1e-9  # relative violation at or below this counts as zero

# Internal metric name -> field name on the record's metrics.
# CHECK THESE against `schemas.Metrics` in mech_llm: they were written from the
# project docs (mass, max displacement, stiffness, safety factor), not from the
# code. Only this table needs to change if a name differs.
KEYMAP = {
    "mass": "mass_g",
    "displacement": "max_disp_mm",
    "stiffness": "stiffness_n_per_mm",
    "safety_factor": "safety_factor",
}


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Limit:
    """kind "max": the metric must be <= value. kind "min": it must be >= value."""
    metric: str
    kind: str
    value: float

    def __post_init__(self) -> None:
        if self.kind not in ("max", "min"):
            raise ValueError(f"limit kind must be 'max' or 'min', got {self.kind!r}")


@dataclass(frozen=True)
class Objective:
    """sense "min": smaller is better. sense "max": larger is better."""
    metric: str
    sense: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.sense not in ("min", "max"):
            raise ValueError(f"objective sense must be 'min' or 'max', got {self.sense!r}")
        if self.weight < 0:
            raise ValueError("objective weight must not be negative")


@dataclass
class Design:
    design_id: str
    status: str
    metrics: dict
    fidelity: Optional[str] = None


def default_limits(max_displacement: float, max_mass: float, min_safety_factor: float) -> list[Limit]:
    """The three limits of a brief."""
    return [
        Limit("displacement", "max", max_displacement),
        Limit("mass", "max", max_mass),
        Limit("safety_factor", "min", min_safety_factor),
    ]


def design_from_record(rec: Any, keymap: Mapping[str, str] = KEYMAP) -> Design:
    """Build a Design from a ResultRecord-like object or dict.

    Reads design_id, status, fidelity and metrics (an object or a dict). Names in
    `keymap` map the internal metric names to the metrics' field names.
    """
    def get(obj: Any, name: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, Mapping):
            return obj.get(name)
        return getattr(obj, name, None)

    m = get(rec, "metrics")
    metrics = {internal: get(m, field_name) for internal, field_name in keymap.items()}
    return Design(
        design_id=str(get(rec, "design_id")),
        status=str(get(rec, "status")),
        metrics=metrics,
        fidelity=get(rec, "fidelity"),
    )


# ----------------------------------------------------------------------------
# 1. Metrics against limits
# ----------------------------------------------------------------------------

@dataclass
class LimitCheck:
    metric: str
    kind: str
    limit: float
    value: Optional[float]      # None when the metric is missing or not finite
    excess: Optional[float]     # amount past the limit, in the metric's units (0 when met)
    violation: Optional[float]  # excess / |limit| (excess itself when the limit is 0)
    ok: bool


@dataclass
class LimitReport:
    checks: list
    total_violation: float      # sum of the per-limit violations that could be computed
    scored: bool                # status success and every limit metric present
    feasible: bool              # scored and every limit met

    def as_dict(self) -> dict:
        """Compact form for a controller snapshot."""
        return {
            "feasible": self.feasible,
            "total_violation": self.total_violation,
            "limits": [
                {"metric": c.metric, "kind": c.kind, "limit": c.limit, "value": c.value,
                 "excess": c.excess, "violation": c.violation, "ok": c.ok}
                for c in self.checks
            ],
        }


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def check_limits(design: Design, limits: Iterable[Limit], tol: float = TOL) -> LimitReport:
    """Violation per limit.

    excess    = how far past the limit the value is (0 when met).
    violation = excess / |limit|, so limits in different units add up. A limit of
                exactly 0 uses the excess itself.
    A violation at or below `tol` is set to 0 (floating-point noise at the limit).
    A missing metric gives value/excess/violation None, ok False, and the design
    becomes unscored.
    """
    checks = []
    scored = design.status == "success"
    for lim in limits:
        v = _num(design.metrics.get(lim.metric))
        if v is None:
            scored = False
            checks.append(LimitCheck(lim.metric, lim.kind, lim.value, None, None, None, False))
            continue
        excess = (v - lim.value) if lim.kind == "max" else (lim.value - v)
        excess = max(0.0, excess)
        scale = abs(lim.value) if lim.value != 0 else 1.0
        viol = excess / scale
        if viol <= tol:
            excess, viol = 0.0, 0.0
        checks.append(LimitCheck(lim.metric, lim.kind, lim.value, v, excess, viol, viol == 0.0))
    total = sum(c.violation for c in checks if c.violation is not None)
    feasible = scored and all(c.ok for c in checks)
    return LimitReport(checks=checks, total_violation=total, scored=scored, feasible=feasible)


# ----------------------------------------------------------------------------
# 2. Constrained Pareto sort
# ----------------------------------------------------------------------------

def _to_min(o: Objective, v: float) -> float:
    return v if o.sense == "min" else -v


def _from_min(o: Objective, v: float) -> float:
    return v if o.sense == "min" else -v


def objective_vector(design: Design, objectives: Sequence[Objective]) -> Optional[tuple]:
    """Objective values in "smaller is better" form, or None if one is missing."""
    vec = []
    for o in objectives:
        v = _num(design.metrics.get(o.metric))
        if v is None:
            return None
        vec.append(_to_min(o, v))
    return tuple(vec)


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """Pareto dominance on "smaller is better" vectors: no worse everywhere, better somewhere."""
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


@dataclass
class Scored:
    design_id: str
    status: str
    scored: bool
    feasible: bool
    violation: Optional[float]           # total violation; None when unscored
    vector_min: Optional[tuple]          # objectives, smaller is better
    report: LimitReport
    fidelity: Optional[str] = None
    front: Optional[int] = None          # 0 is the best front; None when unscored
    tchebycheff: Optional[float] = None  # feasible designs only; lower is better; not used for the order
    rank: Optional[int] = None           # 1 is best; None when unscored
    score: Optional[float] = None        # margin score, feasible designs only; higher is better


def constrained_dominates(a: Scored, b: Scored) -> bool:
    """Constrained dominance: feasible beats infeasible; two infeasible designs are
    compared by total violation; two feasible designs by Pareto dominance."""
    if a.feasible and not b.feasible:
        return True
    if b.feasible and not a.feasible:
        return False
    if not a.feasible:
        return a.violation < b.violation
    return dominates(a.vector_min, b.vector_min)


def sort_fronts(items: Sequence[Scored]) -> list[list[int]]:
    """Non-dominated sorting under constrained dominance. Returns fronts as lists of
    indices into `items` (front 0 first). All items must be scored."""
    n = len(items)
    dominated_by_me: list[list[int]] = [[] for _ in range(n)]
    dominators = [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            if constrained_dominates(items[i], items[j]):
                dominated_by_me[i].append(j)
                dominators[j] += 1
            elif constrained_dominates(items[j], items[i]):
                dominated_by_me[j].append(i)
                dominators[i] += 1
    fronts: list[list[int]] = []
    current = [i for i in range(n) if dominators[i] == 0]
    while current:
        fronts.append(current)
        nxt = []
        for i in current:
            for j in dominated_by_me[i]:
                dominators[j] -= 1
                if dominators[j] == 0:
                    nxt.append(j)
        current = nxt
    return fronts


# ----------------------------------------------------------------------------
# 3. Weighted Tchebycheff
# ----------------------------------------------------------------------------

def _normalized_weights(objectives: Sequence[Objective]) -> list[float]:
    total = sum(o.weight for o in objectives)
    if total <= 0:
        raise ValueError("objective weights must sum to more than 0")
    return [o.weight / total for o in objectives]


def tchebycheff(vector_min: Sequence[float], weights: Sequence[float],
                ideal_min: Sequence[float], nadir_min: Sequence[float]) -> float:
    """max over objectives of  weight * (value - ideal) / (nadir - ideal).

    Lower is better; 0 means the design sits on the ideal point in every objective
    that has weight. An objective whose nadir equals its ideal (no spread) adds 0.
    `weights` are used as given (score_designs normalizes them to sum to 1).
    """
    terms = []
    for v, w, z, n in zip(vector_min, weights, ideal_min, nadir_min):
        rng = n - z
        terms.append(0.0 if rng <= 0 else w * (v - z) / rng)
    return max(terms)


# ----------------------------------------------------------------------------
# 4. Hypervolume
# ----------------------------------------------------------------------------

def hypervolume(points_min: Iterable[Sequence[float]], reference_min: Sequence[float]) -> float:
    """Exact hypervolume of the region dominated by the points and bounded by the
    reference point (everything "smaller is better"). Points that are not strictly
    better than the reference in every objective add nothing. Slicing over the last
    objective; fine for tens of points and up to four objectives."""
    ref = tuple(reference_min)
    pts = [tuple(p) for p in points_min if all(x < r for x, r in zip(p, ref))]
    return _hv(pts, ref)


def _hv(pts: list, ref: tuple) -> float:
    pts = [p for p in pts if all(x < r for x, r in zip(p, ref))]
    if not pts:
        return 0.0
    if len(ref) == 1:
        return ref[0] - min(p[0] for p in pts)
    pts.sort(key=lambda p: p[-1])
    total = 0.0
    for i, p in enumerate(pts):
        upper = pts[i + 1][-1] if i + 1 < len(pts) else ref[-1]
        depth = upper - p[-1]
        if depth > 0:
            total += depth * _hv([q[:-1] for q in pts[: i + 1]], ref[:-1])
    return total


def reference_from_limits(objectives: Sequence[Objective], limits: Sequence[Limit]) -> dict:
    """Reference point = the brief's limit on each objective's metric, in the metric's
    units. Every feasible design lies inside it, and the same brief gives the same
    reference in every run, so hypervolumes compare across runs. Raises if an
    objective has no limit; pass an explicit reference then."""
    by_metric = {lim.metric: lim.value for lim in limits}
    missing = [o.metric for o in objectives if o.metric not in by_metric]
    if missing:
        raise ValueError(f"no limit to use as reference for: {', '.join(missing)}")
    return {o.metric: by_metric[o.metric] for o in objectives}


# ----------------------------------------------------------------------------
# Scoring a set of designs
# ----------------------------------------------------------------------------

def margin_score(metrics: Mapping[str, Any], objectives: Sequence[Objective], limits: Sequence[Limit]) -> Optional[float]:
    """The margin score of one design, higher is better (0 = every term sits on its limit, 1 = zero).

        score = sum over terms of  w * (1 - value / limit),   weights normalized to sum to 1

    A term is a smaller-is-better objective with a positive weight that has a "max" limit (mass and
    displacement in a brief). Safety factor has a "min" limit and adds no term: it only decides
    feasibility. Because it divides by the limit, the score does not depend on the other designs
    in the set. Returns None when no term applies or a term's metric is missing.
    """
    caps = {lim.metric: lim.value for lim in limits if lim.kind == "max" and lim.value > 0}
    terms = [(o.weight, o.metric) for o in objectives if o.sense == "min" and o.weight > 0 and o.metric in caps]
    total = sum(w for w, _ in terms)
    if total <= 0:
        return None
    score = 0.0
    for w, metric in terms:
        v = _num(metrics.get(metric))
        if v is None:
            return None
        score += (w / total) * (1.0 - v / caps[metric])
    return score


@dataclass
class Ranking:
    entries: list                      # ranked scored designs first, then unscored in input order
    fronts: list                       # design ids per front, front 0 first (scored designs only)
    ideal: Optional[dict]              # best value per objective metric (natural units), or None
    nadir: Optional[dict]              # worst value per objective metric (natural units), or None
    objectives: list = field(default_factory=list)
    limits: list = field(default_factory=list)

    def ids(self) -> list[str]:
        return [e.design_id for e in self.entries]

    def get(self, design_id: str) -> Scored:
        for e in self.entries:
            if e.design_id == design_id:
                return e
        raise KeyError(design_id)


def score_designs(designs: Iterable[Design], objectives: Sequence[Objective], limits: Sequence[Limit],
                  bounds: Optional[Mapping[str, tuple]] = None, tol: float = TOL) -> Ranking:
    """Limits, constrained Pareto fronts, margin scores, Tchebycheff scores and a ranking.

    Ranking order: every feasible design first, best margin score first (margin_score; higher
    is better), then every infeasible design by total violation, then by design id. The Pareto
    fronts are still computed and kept on each entry (`front`, `Ranking.fronts`) but no longer
    order anything. If no margin term applies (no weighted mass or displacement objective with a
    limit) the feasible designs fall back to the Tchebycheff score, lower first. Unscored
    designs follow, in input order, with rank None.

    The margin score divides by the limits, so it does not change when other designs come and
    go. Tchebycheff reference points come from the feasible designs (ideal = best,
    nadir = worst of each objective) unless `bounds` gives (best, worst) for a metric
    in natural units, which then replaces the feasible-set value for that metric.
    Weights are normalized to sum to 1. design_id values must be unique.
    """
    objectives = list(objectives)
    limits = list(limits)
    designs_list = list(designs)
    weights = _normalized_weights(objectives)

    items: list[Scored] = []
    for d in designs_list:
        rep = check_limits(d, limits, tol)
        vec = objective_vector(d, objectives)
        scored = rep.scored and vec is not None
        items.append(Scored(
            design_id=d.design_id, status=d.status, scored=scored,
            feasible=scored and rep.feasible,
            violation=rep.total_violation if scored else None,
            vector_min=vec, report=rep, fidelity=d.fidelity,
        ))

    scored_items = [it for it in items if it.scored]
    fronts_idx = sort_fronts(scored_items)
    for f, idxs in enumerate(fronts_idx):
        for i in idxs:
            scored_items[i].front = f

    feas = [it for it in scored_items if it.feasible]
    ideal_min: list = []
    nadir_min: list = []
    for k, o in enumerate(objectives):
        if bounds and o.metric in bounds:
            best, worst = bounds[o.metric]
            ideal_min.append(_to_min(o, best))
            nadir_min.append(_to_min(o, worst))
        elif feas:
            col = [it.vector_min[k] for it in feas]
            ideal_min.append(min(col))
            nadir_min.append(max(col))
        else:
            ideal_min.append(None)
            nadir_min.append(None)
    have_ref = all(v is not None for v in ideal_min) and all(v is not None for v in nadir_min)
    if have_ref:
        for it in feas:
            it.tchebycheff = tchebycheff(it.vector_min, weights, ideal_min, nadir_min)

    metrics_of = {d.design_id: d.metrics for d in designs_list}
    for it in feas:
        it.score = margin_score(metrics_of[it.design_id], objectives, limits)
    use_margin = bool(feas) and all(it.score is not None for it in feas)

    def sort_key(it: Scored):
        if not it.feasible:
            return (1, math.inf if it.violation is None else it.violation, it.design_id)
        if use_margin:
            return (0, -it.score, it.design_id)
        return (0, math.inf if it.tchebycheff is None else it.tchebycheff, it.design_id)

    ranked = sorted(scored_items, key=sort_key)
    for r, it in enumerate(ranked, start=1):
        it.rank = r
    unscored = [it for it in items if not it.scored]

    return Ranking(
        entries=ranked + unscored,
        fronts=[[scored_items[i].design_id for i in idxs] for idxs in fronts_idx],
        ideal={o.metric: _from_min(o, v) for o, v in zip(objectives, ideal_min)} if have_ref else None,
        nadir={o.metric: _from_min(o, v) for o, v in zip(objectives, nadir_min)} if have_ref else None,
        objectives=objectives,
        limits=limits,
    )


def front_hypervolume(ranking: Ranking, reference: Optional[Mapping[str, float]] = None,
                      ideal: Optional[Mapping[str, float]] = None) -> float:
    """Hypervolume of the feasible designs.

    reference: metric -> value in natural units; defaults to the limits
               (reference_from_limits). Designs beyond it add nothing.
    ideal:     metric -> best value in natural units. When given, the result is
               divided by the volume of the box between ideal and reference, so it
               lies in [0, 1] and has no units.
    """
    objs = ranking.objectives
    if reference is None:
        reference = reference_from_limits(objs, ranking.limits)
    ref_min = tuple(_to_min(o, reference[o.metric]) for o in objs)
    pts = [e.vector_min for e in ranking.entries if e.feasible]
    hv = hypervolume(pts, ref_min)
    if ideal is None:
        return hv
    box = 1.0
    for o, r in zip(objs, ref_min):
        box *= r - _to_min(o, ideal[o.metric])
    if box <= 0:
        raise ValueError("ideal must be better than the reference in every objective")
    return hv / box


# ----------------------------------------------------------------------------
# Config file: which settings are scored, their weights, the limits
# ----------------------------------------------------------------------------

@dataclass
class ScoringConfig:
    objectives: list
    limits: list
    bounds: Optional[dict] = None      # metric -> (best, worst) for Tchebycheff, natural units
    reference: Optional[dict] = None   # metric -> hypervolume reference, natural units

    def score(self, designs: Iterable[Design], tol: float = TOL) -> Ranking:
        return score_designs(designs, self.objectives, self.limits, self.bounds, tol)

    def hypervolume(self, ranking: Ranking, ideal: Optional[Mapping[str, float]] = None) -> float:
        return front_hypervolume(ranking, self.reference, ideal)


_CONFIG_KEYS = {"objectives", "limits", "bounds", "reference"}


def config_from_dict(d: Mapping[str, Any], keymap: Mapping[str, str] = KEYMAP) -> ScoringConfig:
    """Build a ScoringConfig from a dict (the shape of scoring_config.json).

      objectives  list of {"metric", "sense": "min"|"max", "weight" (default 1.0)}; required
      limits      list of {"metric", "kind": "max"|"min", "value"}; may be empty
      bounds      optional {metric: [best, worst]} for the Tchebycheff reference points
      reference   optional {metric: value} for the hypervolume reference point
                  (default: the limits)
    Keys starting with "_" are ignored (use "_note" for comments). Any other unknown
    key, an unknown metric name (not in `keymap`) or a malformed entry raises ValueError,
    so a typo is caught on load.
    """
    unknown = [k for k in d if k not in _CONFIG_KEYS and not str(k).startswith("_")]
    if unknown:
        raise ValueError(f"unknown config key(s): {', '.join(map(str, unknown))}")

    def known(metric: Any) -> str:
        if metric not in keymap:
            raise ValueError(f"unknown metric {metric!r}; known: {', '.join(keymap)}")
        return metric

    raw_objs = d.get("objectives")
    if not raw_objs:
        raise ValueError("config needs at least one objective")
    objectives = [Objective(known(o["metric"]), o["sense"], float(o.get("weight", 1.0))) for o in raw_objs]
    _normalized_weights(objectives)  # raises if every weight is 0
    limits = [Limit(known(x["metric"]), x["kind"], float(x["value"])) for x in d.get("limits", [])]

    bounds = None
    if d.get("bounds"):
        bounds = {}
        for metric, pair in d["bounds"].items():
            if len(pair) != 2:
                raise ValueError(f"bounds for {metric!r} must be [best, worst]")
            bounds[known(metric)] = (float(pair[0]), float(pair[1]))
    reference = None
    if d.get("reference"):
        reference = {known(m): float(v) for m, v in d["reference"].items()}
    return ScoringConfig(objectives, limits, bounds, reference)


def load_config(path: str, keymap: Mapping[str, str] = KEYMAP) -> ScoringConfig:
    with open(path, encoding="utf-8") as f:
        return config_from_dict(json.load(f), keymap)
