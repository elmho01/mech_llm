import sys, json, gmsh
import numpy as np

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.model.add("part")
gmsh.model.occ.importShapes(sys.argv[1])
gmsh.model.occ.synchronize()


def cylinder_fit(tag, n=6):
    """Axis direction, a point on the axis and the radius of a cylinder face, from sample points
    and surface normals. The normals of a cylinder all lie in one plane, and the axis is the
    direction normal to that plane. Returns None when the face is too narrow an arc to tell,
    or does not behave like a cylinder."""
    (u0, v0), (u1, v1) = gmsh.model.getParametrizationBounds(2, tag)
    params = [c for i in range(n) for j in range(n)
              for c in (u0 + (u1 - u0) * (i + 0.5) / n, v0 + (v1 - v0) * (j + 0.5) / n)]
    pts = np.array(gmsh.model.getValue(2, tag, params)).reshape(-1, 3)
    nrm = np.array(gmsh.model.getNormal(tag, params)).reshape(-1, 3)
    s, vt = np.linalg.svd(nrm, full_matrices=False)[1:]
    if s[-1] > 0.02 * s[0] or s[1] < 0.05 * s[0]:
        return None
    a = vt[-1] / np.linalg.norm(vt[-1])
    a = a if a[int(np.argmax(np.abs(a) > 1e-6))] > 0 else -a       # first non-zero component positive
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    x, y = pts @ e1, pts @ e2
    cx, cy, k = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(len(x))], x * x + y * y, rcond=None)[0]
    r = float(np.sqrt(k + cx * cx + cy * cy))
    point = cx * e1 + cy * e2 + float(np.mean(pts @ a)) * a
    if not (np.isfinite(r) and np.isfinite(point).all() and np.isfinite(a).all()):
        return None
    return [round(float(v), 4) for v in a], [round(float(v), 3) for v in point], round(r, 3)


faces = []
for dim, tag in gmsh.model.getEntities(2):      # every face
    x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(dim, tag)
    cx, cy, cz = gmsh.model.occ.getCenterOfMass(dim, tag)
    face = {
        "face": int(tag),                                     # the number the agent refers to
        "type": gmsh.model.getType(dim, tag),                 # "Plane", "Cylinder", ...
        "area_mm2": round(gmsh.model.occ.getMass(dim, tag), 1),
        "center_mm": [round(cx, 1), round(cy, 1), round(cz, 1)],
        "extent_mm": [round(x1 - x0, 1), round(y1 - y0, 1), round(z1 - z0, 1)],
    }
    if face["type"] == "Cylinder":
        try:
            fit = cylinder_fit(tag)
        except Exception:                                      # a failed fit never stops the face list
            fit = None
        if fit:
            face.update(axis=fit[0], axis_point=fit[1], radius_mm=fit[2],
                        bbox_mm=[round(v, 3) for v in (x0, y0, z0, x1, y1, z1)])
    faces.append(face)
gmsh.finalize()
print(json.dumps(faces))
