"""Lists the faces of a STEP file: number, type, area, center and extent. Argument: the STEP file."""
import json
import sys

import gmsh


def describe(dim, tag):
    x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(dim, tag)
    center = gmsh.model.occ.getCenterOfMass(dim, tag)
    return {"face": int(tag),                                     # the number the setup agent refers to
            "type": gmsh.model.getType(dim, tag),                 # "Plane", "Cylinder", ...
            "area_mm2": round(gmsh.model.occ.getMass(dim, tag), 1),
            "center_mm": [round(c, 1) for c in center],
            "extent_mm": [round(x1 - x0, 1), round(y1 - y0, 1), round(z1 - z0, 1)],
            "bbox_mm": [round(v, 1) for v in (x0, y0, z0, x1, y1, z1)]}


def main(step_path):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("part")
    gmsh.model.occ.importShapes(step_path)
    gmsh.model.occ.synchronize()
    faces = [describe(dim, tag) for dim, tag in gmsh.model.getEntities(2)]
    gmsh.finalize()
    return faces


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1])))
