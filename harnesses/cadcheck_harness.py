"""Pictures of one part for the CAD vision check (agents/cad_review.py).

Argument: a JSON file with step_path, out_dir, views, envelope and keep_out.
        Writes <out_dir>/<view>.png for each view in views (iso, side, top, end) and prints
        {"images": {view: path}, "bbox": {"lo": [x, y, z], "hi": [x, y, z]}}.
        With "task": "fit" it draws nothing and prints {"bbox": {...}, "keep_out_mm3": [...]}: the exact solid's
        bounding box and how much of the solid lies inside each keep-out box.
        The three flat views are drawn to scale with mm ticks, the allowed envelope as a green dashed box
        and each keep-out region in red, so a model looking at them has something to measure against.

Runs in its own process because Gmsh is not safe to call from several threads.
"""
import itertools
import json
import sys

import numpy as np

AXES = "xyz"
PART, ENVELOPE, KEEP_OUT = "#9aa5b1", "#1a9850", "#d62728"
LIGHT = np.array([0.4, -0.6, 0.7]) / np.linalg.norm([0.4, -0.6, 0.7])
# view -> title, horizontal axis, vertical axis, depth axis, and +1 when a larger depth coordinate is nearer the viewer
ORTHO = {
    "side": ("side view: x to the right, z up (looking along +y)", 0, 2, 1, -1),
    "top": ("top view: x to the right, y up (looking down)", 0, 1, 2, 1),
    "end": ("end view: y to the right, z up (looking along -x)", 1, 2, 0, 1),
}
ISO = "3D view (x, y, z markers at the lower corner)"


def triangles(step):
    """Surface triangles of the part (n, 3, 3) and its bounding box corners."""
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("check")
        gmsh.model.occ.importShapes(step)
        gmsh.model.occ.synchronize()
        box = np.array(gmsh.model.getBoundingBox(-1, -1))
        diag = np.linalg.norm(box[3:] - box[:3])
        gmsh.option.setNumber("Mesh.MeshSizeMax", diag / 40)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
        gmsh.model.mesh.generate(2)
        ids, coords, _ = gmsh.model.mesh.getNodes()
        xyz = dict(zip(ids.tolist(), coords.reshape(-1, 3)))
        out = []
        for _, tag in gmsh.model.getEntities(2):
            types, _, nodes = gmsh.model.mesh.getElements(2, tag)
            for t, nn in zip(types, nodes):
                if t == 2:                      # 3-node triangles
                    out.append(np.array([xyz[i] for i in nn.tolist()]).reshape(-1, 3, 3))
    finally:
        gmsh.finalize()
    return np.concatenate(out), box[:3], box[3:]


def unit_normals(t):
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def head(fig, title, lo, hi, env):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    lines = [title, "part extent (mm): " + ", ".join(f"{a} {l:.1f} to {h:.1f}" for a, l, h in zip(AXES, lo, hi))]
    if env:
        lines.append("allowed envelope (mm): " + ", ".join(f"{a} {env[a][0]:g} to {env[a][1]:g}" for a in AXES))
    fig.suptitle("\n".join(lines), fontsize=10)
    fig.legend(handles=[Patch(color=PART, label="part"),
                        Line2D([0], [0], color=ENVELOPE, linestyle="--", label="allowed envelope"),
                        Patch(color=KEEP_OUT, alpha=0.3, label="keep-out region")],
               loc="lower center", ncol=3, frameon=False, fontsize=9)


def ortho(fig, name, tris, lo, hi, env, keeps):
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Rectangle
    title, h, v, d, sign = ORTHO[name]
    light = 0.55 + 0.45 * np.abs(unit_normals(tris)[:, d])
    order = np.argsort(sign * tris[:, :, d].mean(axis=1))        # far triangles first, near ones on top
    colors = np.outer(light[order], to_rgb(PART))
    ax = fig.add_subplot(111)
    ax.add_collection(PolyCollection(tris[order][:, :, [h, v]], facecolors=colors, edgecolors=colors,
                                     linewidths=0.2))
    xs, ys = [lo[h], hi[h]], [lo[v], hi[v]]
    if env:
        a, b = env[AXES[h]], env[AXES[v]]
        ax.add_patch(Rectangle((a[0], b[0]), a[1] - a[0], b[1] - b[0], fill=False, ec=ENVELOPE,
                               linewidth=1.8, linestyle="--"))
        xs, ys = xs + list(a), ys + list(b)
    for k in keeps:
        a, b = k[AXES[h]], k[AXES[v]]
        ax.add_patch(Rectangle((a[0], b[0]), a[1] - a[0], b[1] - b[0], fc=KEEP_OUT, alpha=0.25,
                               ec=KEEP_OUT, linewidth=1.2))
        xs, ys = xs + list(a), ys + list(b)
    px, py = 0.05 * (max(xs) - min(xs)), 0.05 * (max(ys) - min(ys))
    ax.set_xlim(min(xs) - px, max(xs) + px)
    ax.set_ylim(min(ys) - py, max(ys) + py)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel(f"{AXES[h]} (mm)")
    ax.set_ylabel(f"{AXES[v]} (mm)")
    head(fig, title, lo, hi, env)
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.16, top=0.86)


def iso(fig, tris, lo, hi, env, keeps):
    from matplotlib.colors import to_rgb
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ax = fig.add_subplot(111, projection="3d")
    light = 0.6 + 0.4 * np.abs(unit_normals(tris) @ LIGHT)
    colors = np.column_stack([np.outer(light, to_rgb(PART)), np.ones(len(tris))])
    ax.add_collection3d(Poly3DCollection(tris, facecolors=colors, edgecolors=colors, linewidths=0.1))
    ax.computed_zorder = False
    points = [lo, hi]

    def draw_box(b, color, style):
        corners = [(x, y, z) for x in b["x"] for y in b["y"] for z in b["z"]]
        for i, j in itertools.combinations(range(8), 2):
            if i ^ j in (1, 2, 4):              # corners that differ along one axis only
                ax.plot(*zip(corners[i], corners[j]), color=color, linestyle=style, linewidth=1.3, zorder=10)
        points.extend(corners)

    if env:
        draw_box(env, ENVELOPE, "--")
    for k in keeps:
        draw_box(k, KEEP_OUT, "-")
    pts = np.array(points, float)
    mid = (pts.min(axis=0) + pts.max(axis=0)) / 2
    half = (pts.max(axis=0) - pts.min(axis=0)).max() / 2 * 1.02
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.set_proj_type("ortho")
    ax.view_init(elev=22, azim=-60)
    ax.set_axis_off()
    corner = mid - half * 0.9
    for i, name in enumerate(AXES):
        d = np.eye(3)[i] * half * 0.22
        ax.plot(*np.array([corner, corner + d]).T, color="#555555", linewidth=1, zorder=10)
        ax.text(*(corner + d * 1.3), name, fontsize=8, color="#555555", zorder=10)
    head(fig, ISO, lo, hi, env)
    fig.subplots_adjust(left=0, right=1, bottom=0.08, top=0.9)


def fit(spec):
    """The bounding box of the solid and the volume of it inside each keep-out box (mm3). Touching a box is 0."""
    import cadquery as cq
    shape = cq.importers.importStep(spec["step_path"]).val()
    bb = shape.BoundingBox()
    inside = []
    for k in spec.get("keep_out") or []:
        (x0, x1), (y0, y1), (z0, z1) = (sorted(k[a]) for a in AXES)
        if min(x1 - x0, y1 - y0, z1 - z0) <= 0:          # a flat box holds no volume
            inside.append(0.0)
            continue
        box = cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, pnt=cq.Vector(x0, y0, z0))
        inside.append(shape.intersect(box).Volume())
    return {"bbox": {"lo": [bb.xmin, bb.ymin, bb.zmin], "hi": [bb.xmax, bb.ymax, bb.zmax]}, "keep_out_mm3": inside}


def render(spec):
    from matplotlib.figure import Figure
    tris, lo, hi = triangles(spec["step_path"])
    env, keeps = spec.get("envelope"), spec.get("keep_out") or []
    images = {}
    for view in spec["views"]:
        fig = Figure(figsize=(8, 8.6))
        if view == "iso":
            iso(fig, tris, lo, hi, env, keeps)
        else:
            ortho(fig, view, tris, lo, hi, env, keeps)
        path = f"{spec['out_dir']}/{view}.png"
        fig.savefig(path, dpi=100)
        images[view] = path
    return {"images": images, "bbox": {"lo": lo.tolist(), "hi": hi.tolist()}}


def main(spec):
    return fit(spec) if spec.get("task") == "fit" else render(spec)


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        print(json.dumps(main(json.load(f))))
