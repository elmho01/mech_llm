import sys, json, gmsh
import numpy as np

# CHANGED: we now receive elements-across and a size floor, not two sizes.
step, msh = sys.argv[1], sys.argv[2]
n_across, size_floor = float(sys.argv[3]), float(sys.argv[4])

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
bb = gmsh.model.getBoundingBox(1, shortest_tag)       # xmin, ymin, zmin, xmax, ymax, zmax
shortest_at = [round((bb[i] + bb[i + 3]) / 2, 1) for i in range(3)]

# NEW: element size = shortest edge / elements across, but never below the
# floor. The floor stops a tiny fillet or chamfer from forcing an
# enormous mesh. The minimum size keeps the same 4:1 ratio you had before.
size_max = max(shortest / n_across, size_floor)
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
}))