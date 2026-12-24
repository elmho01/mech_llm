"""Draws one part with its supports, loaded faces and force. Used by stages/pictures.py.

Argument: a JSON file holding step_path, out_path, rows, load_force_n, title and info.
Runs in its own process because Gmsh is not safe to call from several threads.
"""
import json, sys, textwrap

import gmsh
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

SUPPORT, LOAD, BOTH, OTHER = "#1f6fd6", "#d62728", "#8e44ad", "#b8bec6"
# title, elevation, azimuth
VIEWS = [("3D", 22, -60), ("side (x-z)", 0, -90), ("top (x-y)", 90, -90), ("end (y-z)", 0, 0)]
MAX_PLAIN_TAGS = 40     # a part with no selection gets every face numbered, up to this many
LIGHT = np.array([0.4, -0.6, 0.7]) / np.linalg.norm([0.4, -0.6, 0.7])


def surface_mesh(step):
    """Triangles of each face, keyed by the same face numbers describe_faces() reports."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("view")
    gmsh.model.occ.importShapes(step)
    gmsh.model.occ.synchronize()
    box = np.array(gmsh.model.getBoundingBox(-1, -1))
    diag = np.linalg.norm(box[3:] - box[:3])
    gmsh.option.setNumber("Mesh.MeshSizeMax", diag / 30)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
    gmsh.model.mesh.generate(2)
    ids, coords, _ = gmsh.model.mesh.getNodes()
    xyz = dict(zip(ids.tolist(), coords.reshape(-1, 3)))
    faces = {}
    for _, tag in gmsh.model.getEntities(2):
        types, _, nodes = gmsh.model.mesh.getElements(2, tag)
        for t, nn in zip(types, nodes):
            if t == 2:                      # 3-node triangles
                faces[int(tag)] = np.array([xyz[i] for i in nn.tolist()]).reshape(-1, 3, 3)
    gmsh.finalize()
    return faces, box[:3], box[3:]


def normals(triangles):
    return np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


def centroid(triangles):
    area = np.linalg.norm(normals(triangles), axis=1)
    return (triangles.mean(axis=1) * area[:, None]).sum(axis=0) / area.sum()


def shaded(triangles, color, alpha):
    n = normals(triangles)
    n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    light = 0.6 + 0.4 * np.abs(n @ LIGHT)
    return np.column_stack([np.outer(light, to_rgb(color)), np.full(len(triangles), alpha)])


def draw(ax, faces, lo, hi, support, load, force, plain, elev, azim):
    tris, colors = [], []
    for n, t in faces.items():
        s, l = n in support, n in load
        color = BOTH if s and l else SUPPORT if s else LOAD if l else OTHER
        alpha = 0.95 if s or l else 1.0 if plain else 0.22
        tris.append(t)
        colors.append(shaded(t, color, alpha))
    colors = np.concatenate(colors)
    # one collection, so triangles from all faces are depth sorted together
    ax.add_collection3d(Poly3DCollection(np.concatenate(tris), facecolors=colors,
                                         edgecolors=colors, linewidths=0.1))
    ax.computed_zorder = False
    size = np.linalg.norm(hi - lo)
    points = [lo, hi]

    def tag(n, color):
        ax.text(*centroid(faces[n]), str(n), fontsize=7.5, color="white", fontweight="bold",
                ha="center", va="center", zorder=12,
                bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="white", linewidth=0.7))

    if plain:
        if len(faces) <= MAX_PLAIN_TAGS and elev == 22:     # numbers on the 3D view only
            for n in faces:
                tag(n, "#555e68")
    else:
        for n in sorted((support | load) & set(faces)):
            tag(n, BOTH if n in support and n in load else SUPPORT if n in support else LOAD)
    loaded = [faces[n] for n in load if n in faces]
    if loaded and force is not None and np.linalg.norm(force) > 0:
        start = centroid(np.concatenate(loaded))
        vec = np.array(force, float) / np.linalg.norm(force) * 0.3 * size
        ax.quiver(*start, *vec, color="black", linewidth=2, arrow_length_ratio=0.28, zorder=11)
        points.append(start + vec)
    pts = np.array(points)
    mid = (pts.min(axis=0) + pts.max(axis=0)) / 2
    half = (pts.max(axis=0) - pts.min(axis=0)).max() / 2 * 1.02
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    corner = mid - half * 0.9       # small x, y, z marker
    for i, name in enumerate("xyz"):
        d = np.eye(3)[i] * half * 0.22
        ax.plot(*np.array([corner, corner + d]).T, color="#555555", linewidth=1, zorder=10)
        ax.text(*(corner + d * 1.3), name, fontsize=7, color="#555555", zorder=10)


def main(spec):
    faces, lo, hi = surface_mesh(spec["step_path"])
    rows, force = spec["rows"], spec.get("load_force_n")
    plain = not any(r["support_faces"] or r["load_faces"] for r in rows)
    unknown = sorted({n for r in rows for n in r["support_faces"] + r["load_faces"]} - set(faces))
    fig = Figure(figsize=(16, 4.4 * len(rows) + 1.2))
    for k, row in enumerate(rows):
        support, load = set(row["support_faces"]), set(row["load_faces"])
        for c, (title, elev, azim) in enumerate(VIEWS):
            ax = fig.add_subplot(len(rows), len(VIEWS), k * len(VIEWS) + c + 1, projection="3d")
            draw(ax, faces, lo, hi, support, load, force, plain, elev, azim)
            if c == 0 and not plain:
                title = f"{row['label']}\nsupport {sorted(support)}  load {sorted(load)}\n{title}"
            elif c == 0 and row["label"]:
                title = f"{row['label']}\n{title}"
            ax.set_title(title, fontsize=9)
    head = [spec.get("title") or spec["step_path"]]
    if force is not None:
        head.append(f"force (fx, fy, fz) = {tuple(force)} N")
    head += [textwrap.shorten(line, 170) for line in spec.get("info", [])]
    if unknown:
        head.append(f"faces {unknown} are not on this part")
    fig.suptitle("\n".join(head), fontsize=11)
    if not plain:
        fig.legend(handles=[Patch(color=SUPPORT, label="support"), Patch(color=LOAD, label="load"),
                            Patch(color=OTHER, label="other faces (see-through)")],
                   loc="lower center", ncol=3, frameon=False)
    height = fig.get_figheight()
    fig.subplots_adjust(left=0, right=1, bottom=0.4 / height, wspace=0, hspace=0.15,
                        top=1 - (0.25 * len(head) + 0.75) / height)
    fig.savefig(spec["out_path"], dpi=110)
    return {"n_faces": len(faces), "unknown_faces": unknown}


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        print(json.dumps(main(json.load(f))))
