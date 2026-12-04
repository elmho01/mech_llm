import runpy, sys, json, cadquery as cq

ns = runpy.run_path(sys.argv[1])
if "result" not in ns:
    raise RuntimeError("script did not define `result`")
wp = ns["result"]
cq.exporters.export(wp, sys.argv[2])
s = wp.val()
bb = s.BoundingBox()
print(json.dumps({
    "valid": bool(s.isValid()),
    "n_solids": wp.solids().size(),
    "volume_mm3": s.Volume(),
    "bbox_mm": [bb.xlen, bb.ylen, bb.zlen],
}))