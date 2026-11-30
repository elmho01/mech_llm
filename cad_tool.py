# cad_tool.py
import subprocess, sys, json, pathlib, textwrap

HARNESS = textwrap.dedent('''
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
''')

def build(script_path, step_path, timeout_s=60):
    harness = pathlib.Path(script_path).with_suffix(".harness.py")
    harness.write_text(HARNESS)
    try:
        p = subprocess.run([sys.executable, str(harness), script_path, step_path],
                           capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ok": False, "stage": "script", "error": f"timeout after {timeout_s}s"}
    if p.returncode != 0:
        return {"ok": False, "stage": "script", "error": p.stderr.strip()[-1500:]}
    info = json.loads(p.stdout.strip().splitlines()[-1])
    problems = []
    if not info["valid"]: problems.append("shape failed isValid()")
    if info["n_solids"] != 1: problems.append(f"expected 1 solid, got {info['n_solids']}")
    if info["volume_mm3"] <= 0: problems.append("non-positive volume")
    return {"ok": not problems, "stage": "gate", "problems": problems, **info}
