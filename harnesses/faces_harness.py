import sys, json, gmsh

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.model.add("part")
gmsh.model.occ.importShapes(sys.argv[1])
gmsh.model.occ.synchronize()

faces = []
for dim, tag in gmsh.model.getEntities(2):      # every face
    x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(dim, tag)
    cx, cy, cz = gmsh.model.occ.getCenterOfMass(dim, tag)
    faces.append({
        "face": int(tag),                                     # the number the agent refers to
        "type": gmsh.model.getType(dim, tag),                 # "Plane", "Cylinder", ...
        "area_mm2": round(gmsh.model.occ.getMass(dim, tag), 1),
        "center_mm": [round(cx, 1), round(cy, 1), round(cz, 1)],
        "extent_mm": [round(x1 - x0, 1), round(y1 - y0, 1), round(z1 - z0, 1)],
    })
gmsh.finalize()
print(json.dumps(faces))