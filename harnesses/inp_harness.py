# harnesses/inp_harness.py
import sys, json
import numpy as np
import gmsh

# Arguments passed in by run_harness(): the mesh file, the .inp file to
# write, and a JSON file holding the inputs.
msh, inp, spec_path = sys.argv[1], sys.argv[2], sys.argv[3]
spec = json.load(open(spec_path))

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.open(msh)                          # load the mesh file we wrote earlier

# --- All nodes: ids and x,y,z coordinates.
node_ids, coords, _ = gmsh.model.mesh.getNodes()
xyz = {int(i): c for i, c in zip(node_ids, coords.reshape(-1, 3))}

# --- All 10-node tets (gmsh element type 11).
tet_ids, tet_nodes = gmsh.model.mesh.getElementsByType(11)
tet_nodes = tet_nodes.reshape(-1, 10)
# gmsh and CalculiX order the last two mid-edge nodes differently: swap them.
tet_nodes[:, [8, 9]] = tet_nodes[:, [9, 8]]

# --- Every node that sits on a given list of faces.
def face_nodes(faces):
    ids = set()
    for fc in faces:
        n, _, _ = gmsh.model.mesh.getNodes(2, fc, True, False)  # True = include edge nodes
        ids.update(int(i) for i in n)
    return sorted(ids)

support_nodes = face_nodes(spec["support_faces"])

# --- A load with a position: only the triangles of the load faces that come within reach of it carry
# the force. A null coordinate of the position is not compared (usually the one along the force).
point, reach = spec.get("load_point"), spec.get("load_patch_radius_mm")

def near(tri):
    axes = [i for i, v in enumerate(point) if v is not None]
    a, b, c = (xyz[int(i)][axes] for i in tri[:3])
    edge = max(np.linalg.norm(p - q) for p, q in ((a, b), (b, c), (c, a)))
    n = max(1, int(np.ceil(edge / (reach / 2))))        # sample the triangle at most reach/2 apart
    u, v = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
    keep = u + v <= n
    u, v = u[keep][:, None] / n, v[keep][:, None] / n
    target = np.array([point[i] for i in axes])
    return np.linalg.norm(a + u * (b - a) + v * (c - a) - target, axis=1).min() <= reach

# --- Share of the load for each node, from the quadratic surface triangles
# (type 9) on the load faces: corners get 0, each mid-edge node gets area/3.
weight, total_area, loaded, moment = {}, 0.0, set(), np.zeros(3)
for fc in spec["load_faces"]:
    types, _, tri_nodes = gmsh.model.mesh.getElements(2, fc)
    for t, nn in zip(types, tri_nodes):
        if t != 9:
            raise RuntimeError(f"unexpected surface element type {t}")
        for tri in np.array(nn).reshape(-1, 6):
            if point and not near(tri):
                continue
            a, b, c = (xyz[int(i)] for i in tri[:3])     # the 3 corners
            area = 0.5 * np.linalg.norm(np.cross(b - a, c - a))
            total_area += area
            moment += area * (a + b + c) / 3
            loaded.update(int(i) for i in tri)
            for i in tri[3:]:                            # the 3 mid-edge nodes
                weight[int(i)] = weight.get(int(i), 0.0) + area / 3

load_nodes = sorted(loaded)
if not load_nodes:
    where = ", ".join(f"{a} = {v:g}" for a, v in zip("xyz", point or []) if v is not None)
    raise RuntimeError(f"the load faces do not come within {reach:g} mm of the load position ({where})")

# --- Nodal forces. A force put on a blocked direction of a support node goes straight
# into the support and upsets the equilibrium check, so where the load faces touch the
# supports, that direction's share is moved onto the free load nodes.
held, cloads, moved = set(support_nodes), [], 0.0
for d, comp in enumerate(spec["load_force_n"], start=1):
    if comp == 0:
        continue
    use = {i: w for i, w in weight.items() if not (d in spec["support_dofs"] and i in held)}
    total = sum(use.values())
    if total <= 0:
        raise RuntimeError("every loaded node is also a support node")
    moved = max(moved, 1 - total / total_area)
    cloads += [(i, d, comp * w / total) for i, w in use.items()]
if moved < 1e-9:                # rounding in the two area sums, not load that was moved
    moved = 0.0

# Node positions and support nodes, used later to find stress next to supports.
nodes_path = inp.rsplit(".", 1)[0] + ".nodes.npz"
np.savez(nodes_path, ids=np.array(list(xyz), dtype=int), xyz=np.array(list(xyz.values())),
         support=np.array(support_nodes, dtype=int))

# --- Write the CalculiX input file. Lines starting with * are keywords.
m = spec["material"]
with open(inp, "w") as f:
    print("*NODE, NSET=NALL", file=f)
    for i, c in xyz.items():
        print(f"{i}, {c[0]:.6f}, {c[1]:.6f}, {c[2]:.6f}", file=f)

    print("*ELEMENT, TYPE=C3D10, ELSET=EALL", file=f)    # C3D10 = 10-node tet
    for eid, nn in zip(tet_ids, tet_nodes):
        print(f"{int(eid)}, " + ", ".join(str(int(n)) for n in nn), file=f)

    def nset(name, ids):                                  # 16 ids per line
        print(f"*NSET, NSET={name}", file=f)
        for k in range(0, len(ids), 16):
            print(", ".join(str(i) for i in ids[k:k + 16]), file=f)
    nset("SUPPORT", support_nodes)
    nset("LOAD", load_nodes)

    print("*MATERIAL, NAME=MAT", file=f)
    print("*ELASTIC", file=f)
    print(f"{m['E_mpa']}, {m['nu']}", file=f)
    print("*DENSITY", file=f)
    print(f"{m['density_t_mm3']}", file=f)
    print("*SOLID SECTION, ELSET=EALL, MATERIAL=MAT", file=f)

    print("*BOUNDARY", file=f)                  # block the chosen directions on the supports
    for d in spec["support_dofs"]:
        print(f"SUPPORT, {d}, {d}", file=f)

    print("*STEP", file=f)
    print("*STATIC", file=f)                    # linear static analysis
    print("*CLOAD", file=f)                     # forces on nodes: node, direction, value
    for nid, d, value in cloads:
        print(f"{nid}, {d}, {value:.8g}", file=f)
    print("*NODE PRINT, NSET=LOAD", file=f)     # displacement of the load nodes
    print("U", file=f)
    print("*NODE PRINT, NSET=SUPPORT, TOTALS=ONLY", file=f)  # total reaction force
    print("RF", file=f)
    print("*NODE PRINT, NSET=NALL", file=f)      # displacement of every node
    print("U", file=f)
    print("*EL PRINT, ELSET=EALL", file=f)       # stress at each integration point
    print("S", file=f)
    print("*EL FILE", file=f)                   # nodal stresses, written to the .frd file
    print("S", file=f)
    print("*END STEP", file=f)

gmsh.finalize()

# The LAST printed line is the report that write_inp() reads back.
print(json.dumps({"n_nodes": len(xyz), "n_tets": len(tet_ids),
                  "n_support_nodes": len(support_nodes),
                  "n_load_nodes": len(load_nodes),
                  "load_area_mm2": total_area,
                  "load_center_mm": [round(float(v), 2) for v in moment / total_area],
                  "load_moved_fraction": moved, "nodes_path": nodes_path}))