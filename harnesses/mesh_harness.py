"""Meshes a STEP file with 10-node tetrahedra and prints the mesh's numbers.

Arguments: the STEP file, the mesh file to write, elements across the shortest edge, the smallest element size in mm,
and about how many nodes the part may come to (0: no budget).
With only the STEP file and --measure: the part's size and shortest edge, without meshing.
"""
import json
import sys

import gmsh
import numpy as np

# Second-order tets make about this many nodes per (volume / size^3). A rough rule from one mesh: a 34.6e6 mm3 desk at
# 7.5 mm made 637,000 nodes. est_nodes in the output shows how far off it is.
NODES_PER_UNIT = 7.8


def load(step_path):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("part")
    gmsh.model.occ.importShapes(step_path)
    gmsh.model.occ.synchronize()


def part_volume():
    return sum(gmsh.model.occ.getMass(3, tag) for _, tag in gmsh.model.getEntities(3))


def shortest_edge():
    """(length in mm, [x, y, z] of its middle)."""
    length, tag = min((gmsh.model.occ.getMass(1, tag), tag) for _, tag in gmsh.model.getEntities(1))
    box = gmsh.model.getBoundingBox(1, tag)
    return length, [round((box[i] + box[i + 3]) / 2, 1) for i in range(3)]


def measure():
    length, at = shortest_edge()
    box = gmsh.model.getBoundingBox(-1, -1)
    return {"shortest_edge_mm": float(length), "shortest_edge_at_mm": at, "volume_mm3": float(part_volume()),
            "bbox_mm": [round(box[i + 3] - box[i], 2) for i in range(3)]}


def mesh(msh_path, elements_across, size_floor, node_budget):
    """The element size fits elements_across on the shortest edge, but is never below size_floor or the size at which
    the whole part comes to node_budget nodes: a tiny fillet or step must not force an enormous mesh."""
    length, at = shortest_edge()
    volume = part_volume()
    budget_size = (NODES_PER_UNIT * volume / node_budget) ** (1 / 3) if node_budget > 0 and volume > 0 else 0.0
    size = max(length / elements_across, size_floor, budget_size)

    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size / 4)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
    gmsh.option.setNumber("Mesh.ElementOrder", 2)
    try:
        gmsh.model.mesh.generate(3)
    except Exception as e:      # a one-line reason, not a traceback: the Builder is shown this text
        sys.exit(f"gmsh could not mesh the part: {' '.join(str(e).split())[:400]}")

    node_tags, _, _ = gmsh.model.mesh.getNodes()
    types, element_tags, _ = gmsh.model.mesh.getElements(dim=3)
    tets = np.concatenate(element_tags)
    quality = np.array(gmsh.model.mesh.getElementQualities(tets, "minSICN"))
    volumes = np.array(gmsh.model.mesh.getElementQualities(tets, "volume"))
    gmsh.write(msh_path)
    return {"element_types": [int(t) for t in types], "n_nodes": len(node_tags), "n_tets": len(tets),
            "sicn_min": float(quality.min()), "sicn_mean": float(quality.mean()),
            "n_inverted": int((quality <= 0).sum()), "mesh_volume_mm3": float(volumes.sum()),
            "shortest_edge_mm": float(length), "shortest_edge_at_mm": at,
            "size_max_mm": float(size),                     # the element size used
            "size_budget_mm": round(budget_size, 3),        # the least size the node budget allows
            "est_nodes": int(NODES_PER_UNIT * volume / size ** 3)}


def main(args):
    load(args[0])
    if args[1] == "--measure":
        out = measure()
    else:
        out = mesh(args[1], float(args[2]), float(args[3]), float(args[4]))
    gmsh.finalize()
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:])))
