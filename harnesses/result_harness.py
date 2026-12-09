# harnesses/result_harness.py
"""Draws one simulation's results on the deformed part: von Mises stress and deflection. Used by live_view.py.

Argument: a JSON file holding folder (a solve's folder), out_path and title.
Reads job.inp, job.nodes.npz, sim_record.json, and job.gpu.npz (GPU solve) or job.dat and job.frd (CalculiX).
"""
import json, os, pathlib, sys

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
from results import parse_dat, parse_frd_stress, von_mises

TET_FACES = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]]       # corners only
LIGHT = np.array([0.4, -0.6, 0.7]) / np.linalg.norm([0.4, -0.6, 0.7])
DRAWN_MOVEMENT = 0.08       # the largest movement is drawn as this share of the part's size


def read_elements(inp):
    """Node ids of every tetrahedron in the deck."""
    rows, inside = [], False
    with open(inp) as f:
        for line in f:
            if line.startswith("*"):
                if inside:
                    break
                inside = line.upper().startswith("*ELEMENT")
            elif inside:
                rows.append([int(v) for v in line.split(",")[1:]])
    return np.array(rows, dtype=np.int64)


def surface(conn):
    """The triangles on the outside: faces that belong to one tetrahedron only."""
    faces = conn[:, :4][:, TET_FACES].reshape(-1, 3)
    _, first, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    return faces[first[count == 1]]


def fields(folder, solver, size):
    """Displacement (size x 3) and von Mises stress (size), indexed by node id."""
    u, stress = np.zeros((size, 3)), np.zeros(size)
    if solver == "CalculiX":
        rows = parse_dat(folder / "job.dat")[("displacements", "NALL")]
        u[rows[:, 0].astype(int)] = rows[:, 1:4]
        ids, six = parse_frd_stress(folder / "job.frd")
        stress[ids] = von_mises(six)
    else:
        with np.load(folder / "job.gpu.npz") as d:
            u[d["node_ids"]] = d["u"]
            stress[d["node_ids"]] = von_mises(d["node_stress"])
    return u, stress


def shaded(triangles, colors):
    n = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    out = np.array(colors, dtype=float)
    out[:, :3] *= (0.75 + 0.25 * np.abs(n @ LIGHT))[:, None]
    return out


def draw(ax, before, after, colors, elev, azim):
    """The deformed part in colour and the unloaded shape as a faint grey ghost."""
    ghost = np.tile([0.55, 0.55, 0.55, 0.07], (len(before), 1))
    face = np.concatenate([ghost, shaded(after, colors)])
    edge = face.copy()
    edge[:len(before), 3] = 0.0
    # one collection, so all triangles are depth sorted together
    ax.add_collection3d(Poly3DCollection(np.concatenate([before, after]), facecolors=face,
                                         edgecolors=edge, linewidths=0.1))
    pts = np.concatenate([before, after]).reshape(-1, 3)
    mid = (pts.min(axis=0) + pts.max(axis=0)) / 2
    half = (pts.max(axis=0) - pts.min(axis=0)).max() / 2 * 1.02
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def main(spec):
    folder = pathlib.Path(spec["folder"])
    record = json.loads((folder / "sim_record.json").read_text())
    conn = read_elements(folder / "job.inp")
    with np.load(folder / "job.nodes.npz") as d:
        ids, xyz = d["ids"], d["xyz"]
    size = int(ids.max()) + 1
    points = np.zeros((size, 3))
    points[ids] = xyz
    u, stress = fields(folder, record.get("solver"), size)
    moved = np.linalg.norm(u, axis=1)

    tris = surface(conn)
    largest = moved[tris].max()
    scale = DRAWN_MOVEMENT * np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)) / largest if largest > 0 else 0.0
    before = points[tris]
    after = before + scale * u[tris]

    top = (record.get("metrics") or {}).get("design_stress_mpa") or stress[tris].max()
    paint = {
        "stress": (ListedColormap(colormaps["OrRd"](np.linspace(0.15, 1, 256))), Normalize(0, top),
                   stress[tris].mean(axis=1)),
        "deflection": (ListedColormap(colormaps["Blues"](np.linspace(0.2, 1, 256))), Normalize(0, largest or 1),
                       moved[tris].mean(axis=1)),
    }
    force = (record.get("inputs") or {}).get("load_force_n") or [0, 0, -1]
    flat = (90, -90, "top (x-y)") if np.argmax(np.abs(force)) == 1 else (0, -90, "side (x-z)")
    panels = [("von Mises stress", "stress", 22, -60), ("deflection", "deflection", 22, -60),
              (f"deflection, {flat[2]}", "deflection", flat[0], flat[1])]
    labels = {"stress": "MPa (scale ends at the design stress)", "deflection": "mm"}

    fig = Figure(figsize=(15, 5.4))
    for k, (name, what, elev, azim) in enumerate(panels):
        cmap, norm, values = paint[what]
        ax = fig.add_subplot(1, len(panels), k + 1, projection="3d")
        draw(ax, before, after, cmap(norm(values)), elev, azim)
        ax.set_title(name, fontsize=11)
        bar = ScalarMappable(norm=norm, cmap=cmap)
        bar.set_array([])
        fig.colorbar(bar, ax=ax, orientation="horizontal", shrink=0.7, pad=0.02, label=labels[what],
                     extend="max" if what == "stress" else "neither")
    fig.suptitle(f"{spec.get('title') or folder.name}\nmovement drawn {scale:.3g} times larger; grey is the "
                 "unloaded shape", fontsize=11)
    fig.subplots_adjust(left=0, right=1, top=0.86, bottom=0.1, wspace=0)
    part = spec["out_path"] + ".part"
    fig.savefig(part, dpi=100, format="png")
    os.replace(part, spec["out_path"])                      # the page never sees half a picture
    return {"triangles": len(tris), "scale": float(scale)}


os.nice(10)                                                 # a picture waits for the campaign's own work
with open(sys.argv[1]) as f:
    result = main(json.load(f))
print(json.dumps(result))
