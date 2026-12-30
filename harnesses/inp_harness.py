"""Writes the solver's input deck (CalculiX format) of a mesh with its supports and load.

Arguments: the mesh file, the .inp file to write, a JSON file with support_faces, load_faces, load_force_n, load_point,
load_patch_radius_mm, material and support_dofs. Also saves the node positions as <deck>.nodes.npz.
"""
import json
import sys

import gmsh
import numpy as np


# ---------------- reading the mesh ----------------
def read_nodes():
    """{node id: [x, y, z]}"""
    ids, coords, _ = gmsh.model.mesh.getNodes()
    return {int(i): c for i, c in zip(ids, coords.reshape(-1, 3))}


def read_tets():
    """(element ids, their 10 nodes each) in CalculiX's order."""
    ids, nodes = gmsh.model.mesh.getElementsByType(11)
    nodes = nodes.reshape(-1, 10)
    nodes[:, [8, 9]] = nodes[:, [9, 8]]         # gmsh and CalculiX order the last two mid-edge nodes differently
    return ids, nodes


def face_nodes(faces):
    ids = set()
    for face in faces:
        nodes, _, _ = gmsh.model.mesh.getNodes(2, face, True, False)        # True: the nodes on its edges too
        ids.update(int(i) for i in nodes)
    return sorted(ids)


# ---------------- the load ----------------
def patch_shares(corners, point, reach):
    """The part of a triangle within `reach` of the load position: (the integral of each of its 6 nodes' shape
    functions over that part, its area, its first moment), or None when no part is. The triangle is cut into small
    ones and those with their centre inside are kept, so the loaded area does not depend on the element size. A null
    coordinate of the position is not compared (usually the one along the force)."""
    axes = [i for i, v in enumerate(point) if v is not None]
    target = np.array([point[i] for i in axes])
    a, b, c = corners
    edge = max(np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c))
    if np.linalg.norm(a[axes] - target) - edge > reach:         # no point of it can be close enough
        return None
    n = max(1, int(np.ceil(edge / (reach / 20))))
    i, j = (g.ravel() for g in np.meshgrid(np.arange(n), np.arange(n)))
    up, down = i + j < n, i + j < n - 1                          # the n*n small triangles, all of one size
    u = np.concatenate([i[up] + 1 / 3, i[down] + 2 / 3]) / n
    v = np.concatenate([j[up] + 1 / 3, j[down] + 2 / 3]) / n
    points = a + u[:, None] * (b - a) + v[:, None] * (c - a)
    inside = np.linalg.norm(points[:, axes] - target, axis=1) <= reach
    if not inside.any():
        return None
    size = 0.5 * np.linalg.norm(np.cross(b - a, c - a))
    if inside.all():                                             # exact for a whole triangle
        third = size / 3
        return np.array([0, 0, 0, third, third, third]), size, size * (a + b + c) / 3
    u, v = u[inside], v[inside]
    w = 1 - u - v
    shape = np.column_stack([w * (2 * w - 1), u * (2 * u - 1), v * (2 * v - 1), 4 * w * u, 4 * u * v, 4 * v * w])
    part = size / n ** 2
    return shape.sum(axis=0) * part, inside.sum() * part, points[inside].sum(axis=0) * part


def load_shares(xyz, load_faces, point, reach):
    """(weight of each node, loaded nodes, area, center) of the load: an even pressure over the load faces, or over
    what is within `reach` of the load position. On a whole quadratic triangle that puts nothing on the corners and a
    third of the area on each mid-edge node."""
    weight, loaded, area, moment = {}, set(), 0.0, np.zeros(3)
    for face in load_faces:
        types, _, triangles = gmsh.model.mesh.getElements(2, face)
        for kind, nodes in zip(types, triangles):
            if kind != 9:
                raise RuntimeError(f"unexpected surface element type {kind}")
            for tri in np.array(nodes).reshape(-1, 6):
                corners = a, b, c = [xyz[int(i)] for i in tri[:3]]
                if point:
                    part = patch_shares(corners, point, reach)
                    if part is None:
                        continue
                    shares, size, first = part
                else:
                    size = 0.5 * np.linalg.norm(np.cross(b - a, c - a))
                    shares, first = [0, 0, 0, size / 3, size / 3, size / 3], size * (a + b + c) / 3
                area += size
                moment += first
                loaded.update(int(i) for i in tri)
                for i, share in zip(tri, shares):
                    if share:
                        weight[int(i)] = weight.get(int(i), 0.0) + float(share)
    if not loaded:
        where = ", ".join(f"{a} = {v:g}" for a, v in zip("xyz", point or []) if v is not None)
        raise RuntimeError(f"the load faces do not come within {reach:g} mm of the load position ({where})")
    return weight, sorted(loaded), float(area), moment / area


def nodal_forces(weight, area, force, support_nodes, support_dofs):
    """([(node, direction, force)], share of the load moved). A force on a blocked direction of a support node goes
    straight into the support and upsets the equilibrium check, so that share is moved onto the free load nodes."""
    held, forces, moved = set(support_nodes), [], 0.0
    for d, component in enumerate(force, start=1):
        if component == 0:
            continue
        use = {i: w for i, w in weight.items() if not (d in support_dofs and i in held)}
        total = sum(use.values())
        if total <= 0:
            raise RuntimeError("every loaded node is also a support node")
        moved = max(moved, 1 - total / area)
        forces += [(i, d, component * w / total) for i, w in use.items()]
    return forces, (0.0 if moved < 1e-9 else moved)         # below that it is rounding in the two sums


# ---------------- writing the deck ----------------
def node_set(name, ids):
    """16 ids per line."""
    return [f"*NSET, NSET={name}"] + [", ".join(str(i) for i in ids[k:k + 16]) for k in range(0, len(ids), 16)]


def write_deck(path, xyz, tet_ids, tet_nodes, support_nodes, load_nodes, forces, material, support_dofs):
    """Lines starting with * are keywords."""
    with open(path, "w") as f:
        def put(lines):
            f.writelines(line + "\n" for line in lines)

        put(["*NODE, NSET=NALL"])
        put(f"{i}, {c[0]:.6f}, {c[1]:.6f}, {c[2]:.6f}" for i, c in xyz.items())
        put(["*ELEMENT, TYPE=C3D10, ELSET=EALL"])                       # C3D10: 10-node tetrahedron
        put(f"{int(e)}, " + ", ".join(str(int(n)) for n in nodes) for e, nodes in zip(tet_ids, tet_nodes))
        put(node_set("SUPPORT", support_nodes))
        put(node_set("LOAD", load_nodes))
        put(["*MATERIAL, NAME=MAT",
             "*ELASTIC", f"{material['E_mpa']}, {material['nu']}",
             "*DENSITY", f"{material['density_t_mm3']}",
             "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT",
             "*BOUNDARY"])
        put(f"SUPPORT, {d}, {d}" for d in support_dofs)
        put(["*STEP", "*STATIC", "*CLOAD"])                             # linear static, forces on nodes
        put(f"{node}, {d}, {value:.8g}" for node, d, value in forces)
        put(["*NODE PRINT, NSET=LOAD", "U",                             # the results to write
             "*NODE PRINT, NSET=SUPPORT, TOTALS=ONLY", "RF",
             "*NODE PRINT, NSET=NALL", "U",
             "*EL PRINT, ELSET=EALL", "S",
             "*EL FILE", "S",
             "*END STEP"])


def main(msh_path, inp_path, spec_path):
    with open(spec_path) as f:
        spec = json.load(f)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.open(msh_path)
    xyz = read_nodes()
    tet_ids, tet_nodes = read_tets()
    support_nodes = face_nodes(spec["support_faces"])
    weight, load_nodes, area, center = load_shares(xyz, spec["load_faces"], spec["load_point"],
                                                   spec["load_patch_radius_mm"])
    gmsh.finalize()

    forces, moved = nodal_forces(weight, area, spec["load_force_n"], support_nodes, spec["support_dofs"])
    write_deck(inp_path, xyz, tet_ids, tet_nodes, support_nodes, load_nodes, forces, spec["material"],
               spec["support_dofs"])
    nodes_path = inp_path.rsplit(".", 1)[0] + ".nodes.npz"          # used later to find stress next to supports
    np.savez(nodes_path, ids=np.array(list(xyz), dtype=int), xyz=np.array(list(xyz.values())),
             support=np.array(support_nodes, dtype=int))
    return {"n_nodes": len(xyz), "n_tets": len(tet_ids), "n_support_nodes": len(support_nodes),
            "n_load_nodes": len(load_nodes), "load_area_mm2": area,
            "load_center_mm": [round(float(v), 2) for v in center], "load_moved_fraction": moved,
            "nodes_path": nodes_path}


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:])))
