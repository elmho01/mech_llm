"""Join the faces of one bore. A hole's wall is one cylinder, but the CAD file can store it as
several faces (two halves, or pieces end to end). Cylinders that share an axis and a radius are
one bore: the setup agent sees them as one entry, and choosing it chooses every piece.

Needs the axis, axis point, radius and bounding box that harnesses/faces_harness.py adds to each
cylinder face. A face without them is never joined to another.
"""
import math

AXIS_TOL = 1e-4        # 1 - |cos| of the angle between two axes (about 0.8 degrees)
RADIUS_TOL_MM = 0.05
LINE_TOL_MM = 0.1      # how far one axis point may lie from the other axis


def has_geometry(f):
    return f.get("type") == "Cylinder" and all(f.get(k) for k in ("axis", "axis_point", "radius_mm", "bbox_mm"))


def same_bore(a, b):
    """Same axis line and same radius."""
    if not (has_geometry(a) and has_geometry(b)):
        return False
    if abs(a["radius_mm"] - b["radius_mm"]) > RADIUS_TOL_MM:
        return False
    if abs(sum(x * y for x, y in zip(a["axis"], b["axis"]))) < 1 - AXIS_TOL:
        return False
    d = [q - p for p, q in zip(a["axis_point"], b["axis_point"])]
    along = sum(x * y for x, y in zip(d, a["axis"]))
    off = [x - along * u for x, u in zip(d, a["axis"])]
    return math.sqrt(sum(x * x for x in off)) <= LINE_TOL_MM


def merge_bores(faces):
    """(faces with each bore as one entry, {representative face: [every CAD face of the bore]}).
    The representative is the lowest face number. A merged entry has the summed area, the
    area-weighted centre, the bounding box of the pieces, and "pieces". Faces that are not
    joined to anything come back unchanged, and members is empty when nothing was joined."""
    parent = list(range(len(faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(faces)):
        for j in range(i + 1, len(faces)):
            if same_bore(faces[i], faces[j]):
                parent[find(j)] = find(i)
    groups = {}
    for i, f in enumerate(faces):
        groups.setdefault(find(i), []).append(f)

    merged, members = [], {}
    for g in groups.values():
        if len(g) == 1:
            merged.append(g[0])
            continue
        g = sorted(g, key=lambda f: f["face"])
        area = sum(f["area_mm2"] for f in g)
        w = [f["area_mm2"] / area if area > 0 else 1 / len(g) for f in g]
        lo = [min(f["bbox_mm"][k] for f in g) for k in range(3)]
        hi = [max(f["bbox_mm"][k + 3] for f in g) for k in range(3)]
        pieces = [f["face"] for f in g]
        merged.append({**g[0], "area_mm2": round(area, 1),
                       "center_mm": [round(sum(wi * f["center_mm"][k] for wi, f in zip(w, g)), 1) for k in range(3)],
                       "extent_mm": [round(h - l, 1) for l, h in zip(lo, hi)],
                       "bbox_mm": lo + hi, "pieces": pieces})
        members[pieces[0]] = pieces
    return sorted(merged, key=lambda f: f["face"]), members


def expand(ids, members):
    """Every CAD face behind these (representative) face numbers."""
    return sorted({m for n in ids for m in members.get(n, [n])})


def representatives(members):
    """{any CAD face of a joined bore: its representative}."""
    return {m: rep for rep, pieces in members.items() for m in pieces}
