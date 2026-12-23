import sys, json, gmsh
import numpy as np

# CHANGED: we now receive elements-across and a size floor, not two sizes.
step, msh = sys.argv[1], sys.argv[2]
n_across, size_floor = float(sys.argv[3]), float(sys.argv[4])
node_budget = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0     # 0: no budget, as before

# Second-order tets: about this many nodes per (volume / size^3). One mesh to calibrate it: a 34.6e6 mm3 desk at
# 7.5 mm made 637,000 nodes (7.8). A rough rule: est_nodes in the output shows how far off it is.
NODES_PER_UNIT = 7.8

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.model.add("part")
gmsh.model.occ.importShapes(step)
gmsh.model.occ.synchronize()

# NEW: measure the length of every edge (dimension 1) in the CAD shape.
# getEntities(1) lists the edges as (dim, tag) pairs, and getMass(1, tag)
# returns an edge's length in mm.
edges = [(gmsh.model.occ.getMass(1, tag), tag) for _, tag in gmsh.model.getEntities(1)]
shortest, shortest_tag = min(edges)
volume = sum(gmsh.model.occ.getMass(3, tag) for _, tag in gmsh.model.getEntities(3))     # mm3 of the whole part
bb = gmsh.model.getBoundingBox(1, shortest_tag)       # xmin, ymin, zmin, xmax, ymax, zmax
shortest_at = [round((bb[i] + bb[i + 3]) / 2, 1) for i in range(3)]

if msh == "--measure":      # the part's numbers only, no mesh: for whoever picks the mesh settings
    box = gmsh.model.getBoundingBox(-1, -1)
    gmsh.finalize()
    print(json.dumps({"shortest_edge_mm": float(shortest), "shortest_edge_at_mm": shortest_at,
                      "volume_mm3": float(volume), "bbox_mm": [round(box[i + 3] - box[i], 2) for i in range(3)]}))
    sys.exit(0)

# NEW: element size = shortest edge / elements across, but never below the
# floor. The floor stops a tiny fillet or chamfer from forcing an
# enormous mesh. The minimum size keeps the same 4:1 ratio you had before.
# NEW: the size also depends on the part's volume. A small step or ledge (a 5 mm foot pad on a 1.2 m desk) makes
# shortest / n_across tiny, and with it millions of nodes. The budget is the size at which the whole part comes
# to about node_budget nodes; the mesh is never finer than that, however small the smallest edge.
budget_size = (NODES_PER_UNIT * volume / node_budget) ** (1 / 3) if node_budget > 0 and volume > 0 else 0.0
size_max = max(shortest / n_across, size_floor, budget_size)
size_min = size_max / 4

gmsh.option.setNumber("Mesh.MeshSizeMax", size_max)
gmsh.option.setNumber("Mesh.MeshSizeMin", size_min)
gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
gmsh.option.setNumber("Mesh.ElementOrder", 2)
try:
    gmsh.model.mesh.generate(3)
except Exception as e:      # a one-line reason, not a traceback: the Builder is shown this text
    print(f"gmsh could not mesh the part: {' '.join(str(e).split())[:400]}", file=sys.stderr)
    sys.exit(1)

node_tags, _, _ = gmsh.model.mesh.getNodes()
types, elem_tags, _ = gmsh.model.mesh.getElements(dim=3)
tets = np.concatenate(elem_tags)
sicn = np.array(gmsh.model.mesh.getElementQualities(tets, "minSICN"))
vols = np.array(gmsh.model.mesh.getElementQualities(tets, "volume"))

gmsh.write(msh)
gmsh.finalize()

print(json.dumps({
    "element_types": [int(t) for t in types],
    "n_nodes": len(node_tags),
    "n_tets": len(tets),
    "sicn_min": float(sicn.min()),
    "sicn_mean": float(sicn.mean()),
    "n_inverted": int((sicn <= 0).sum()),
    "mesh_volume_mm3": float(vols.sum()),
    "shortest_edge_mm": float(shortest),    # NEW: so we can see what drove the size
    "shortest_edge_at_mm": shortest_at,     # where that edge is (its middle)
    "size_max_mm": float(size_max),         # NEW: the size actually used
    "size_budget_mm": round(budget_size, 3),    # the least size the node budget allows (0: no budget)
    "est_nodes": int(NODES_PER_UNIT * volume / size_max ** 3),    # what the size should give, for tuning
}))