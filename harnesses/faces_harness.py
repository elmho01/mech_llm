"""Lists the faces of a STEP file: number, type, area, center and extent, and for a cylinder whether both ends of its
hole are whole circles and how long the hole is. Argument: the STEP file."""
import json
import math
import sys

import gmsh
import numpy as np


def describe(dim, tag):
    x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(dim, tag)
    center = gmsh.model.occ.getCenterOfMass(dim, tag)
    return {"face": int(tag),                                     # the number the setup agent refers to
            "type": gmsh.model.getType(dim, tag),                 # "Plane", "Cylinder", ...
            "area_mm2": round(gmsh.model.occ.getMass(dim, tag), 1),
            "center_mm": [round(c, 1) for c in center],
            "extent_mm": [round(x1 - x0, 1), round(y1 - y0, 1), round(z1 - z0, 1)],
            "bbox_mm": [round(v, 1) for v in (x0, y0, z0, x1, y1, z1)]}


def measure_hole(tag, cylinders):
    """(length, True when both ends are whole circles) of the hole a cylinder face belongs to. Pieces of a hole that
    the CAD split share edges and are measured as one hole."""
    hole = [tag]
    for n in hole:
        near = {int(s) for c in gmsh.model.getAdjacencies(2, n)[1] for s in gmsh.model.getAdjacencies(1, int(c))[0]}
        hole += sorted((near & cylinders) - set(hole))
    low, high = gmsh.model.getParametrizationBounds(2, tag)     # angle around the axis, then distance along it
    axis = np.subtract(gmsh.model.getValue(2, tag, [low[0], high[1]]), gmsh.model.getValue(2, tag, [low[0], low[1]]))
    axis /= np.linalg.norm(axis)

    def along(dim, n, at):
        return float(np.dot(gmsh.model.getValue(dim, n, at), axis))

    ends = []
    for n in hole:
        low, high = gmsh.model.getParametrizationBounds(2, n)
        ends += [along(2, n, [low[0], low[1]]), along(2, n, [low[0], high[1]])]
    turns = [0.0, 0.0]                                          # how far round the circles at each end go
    for _, c in gmsh.model.getBoundary([(2, n) for n in hole], oriented=False):
        if gmsh.model.getType(1, c) == "Circle":
            low, high = gmsh.model.getParametrizationBounds(1, c)
            for i, end in enumerate((min(ends), max(ends))):
                if abs(along(1, c, low) - end) < 0.05:
                    turns[i] += (high[0] - low[0]) / (2 * math.pi)
    return round(max(ends) - min(ends), 1), all(abs(t - 1) < 0.02 for t in turns)


def main(step_path):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("part")
    gmsh.model.occ.importShapes(step_path)
    gmsh.model.occ.synchronize()
    faces = [describe(dim, tag) for dim, tag in gmsh.model.getEntities(2)]
    cylinders = {f["face"] for f in faces if f["type"] == "Cylinder"}
    for f in faces:
        if f["face"] in cylinders:
            f["hole_length_mm"], f["full_ends"] = measure_hole(f["face"], cylinders)
    gmsh.finalize()
    return faces


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1])))
