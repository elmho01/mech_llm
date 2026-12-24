"""Runs a CadQuery script, saves the part as a STEP file and prints what the shape is like.

Arguments: the script (it must define `result`), the STEP file to write.
"""
import json
import runpy
import sys

import cadquery as cq


def main(script_path, step_path):
    variables = runpy.run_path(script_path)
    if "result" not in variables:
        raise RuntimeError("script did not define `result`")
    part = variables["result"]
    cq.exporters.export(part, step_path)
    shape = part.val()
    box = shape.BoundingBox()
    return {"valid": bool(shape.isValid()), "n_solids": part.solids().size(), "volume_mm3": shape.Volume(),
            "bbox_mm": [box.xlen, box.ylen, box.zlen]}


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:])))
