"""Pictures of parts, their supports, loaded faces and force direction.

From code:
  render("part.step", "part.png", support_faces=[1], load_faces=[2], load_force_n=(0, 0, -100))
  render_record("runs/.../sim_record.json")        # or a setup_record.json, or a design record.json

From the command line, on any STEP file, record file or folder:
  python -m stages.pictures                              every record under runs/
  python -m stages.pictures PATH [PATH ...]              folders are searched at any depth
  python -m stages.pictures part.step --support 1 --load 2 --force 0 0 -100
  python -m stages.pictures part.step                    plain picture with face numbers
  options: --out DIR (collect pictures in one place), --redo, --watch

Without --out, a picture goes next to its record. A folder also gets views.html listing
its pictures. The arrow shows the force direction (length not to scale) and starts at the
middle of the loaded faces; the solver spreads the force over those faces.
"""
import argparse, html, json, os, pathlib, sys, tempfile, time
from urllib.parse import quote

from core.processes import run_harness

# record file name -> picture name
RECORDS = {"setup_record.json": "view.png", "sim_record.json": "view.png",
           "record.json": "geometry.png"}


def render(step_path, out_path, support_faces=(), load_faces=(), load_force_n=None,
           title=None, info=(), rows=None, timeout_s=180):
    """Draw one part. Never raises for a bad part: returns {"ok", "path"} or {"ok", "error"}.
    rows, if given, draws several face choices: [{"label", "support_faces", "load_faces"}]."""
    rows = rows or [{"label": "", "support_faces": list(support_faces), "load_faces": list(load_faces)}]
    out_path = pathlib.Path(out_path)
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        spec = {"step_path": str(step_path), "out_path": str(out_path), "rows": rows,
                "load_force_n": None if load_force_n is None else list(load_force_n),
                "title": title, "info": list(info)}
        with tempfile.TemporaryDirectory() as d:
            spec_path = pathlib.Path(d) / "view.json"
            spec_path.write_text(json.dumps(spec))
            r = run_harness("view", [spec_path], timeout_s)
    except Exception as e:              # a picture must not stop a pipeline run
        return {"ok": False, "error": repr(e)}
    if not r["ok"]:
        return {"ok": False, "error": r["error"]}
    return {"ok": True, "path": str(out_path), **r["data"]}


# ---------------- reading records ----------------
def _read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):       # missing, or still being written
        return None


def resolve_step(step, folder):
    """Records hold paths relative to where the run started, so look upward from the record."""
    step, folder = pathlib.Path(step), pathlib.Path(folder).resolve()
    tries = [base / step for base in (folder, *folder.parents)]
    tries += [step, folder / step.name, folder.parent / step.name]
    return next((p for p in tries if p.is_file()), None)


def _metric_line(metrics):
    m = metrics or {}
    parts = []
    if m.get("mass_t") is not None:
        parts.append(f"mass {m['mass_t'] * 1e6:.1f} g")
    if m.get("max_disp_mm") is not None:
        parts.append(f"max displacement {m['max_disp_mm']:.4g} mm")
    if m.get("safety_factor") is not None:
        parts.append(f"safety factor {m['safety_factor']:.2f}")
    return ["   |   ".join(parts)] if parts else []


def spec_from_record(path):
    """Arguments for render() from a record file, or None if it holds nothing to draw."""
    path = pathlib.Path(path).resolve()
    data = _read(path)
    if not isinstance(data, dict):
        return None
    folder = path.parent
    name = "/".join(folder.parts[-2:])
    if path.name == "record.json":                       # a design: geometry only
        if data.get("status") != "success" or "script_path" not in data:
            return None
        step = str(pathlib.Path(data["script_path"]).with_suffix(".step"))
        out = dict(step=step, title=f"{name}: design", info=[], force=None,
                   rows=[{"label": "geometry only", "support_faces": [], "load_faces": []}])
    elif path.name == "sim_record.json":
        i = data.get("inputs") or {}
        info = _metric_line(data.get("metrics")) if data.get("status") == "success" else []
        if data.get("error"):
            info.append(f"{data.get('stage')}: {data['error']}")
        out = dict(step=i.get("step_path"), force=i.get("load_force_n") or None,
                   title=f"{name}: simulation {data.get('status')}", info=info,
                   rows=[{"label": "simulated", "support_faces": i.get("support_faces") or [],
                          "load_faces": i.get("load_faces") or []}])
    else:                                                # setup_record.json
        sim = data.get("sim") or {}
        sims = [sim.get("inputs") or {}]
        sims += [(_read(p) or {}).get("inputs") or {} for p in sorted(folder.glob("attempt*/sim_record.json"))]
        first = lambda key: next((s[key] for s in sims if s.get(key)), None)
        rows = []
        for a in data.get("attempts", []):
            if a.get("support_faces") is None:
                continue
            label = f"answer {a['attempt']}: {a['outcome']}"
            if rows and (rows[-1]["support_faces"], rows[-1]["load_faces"]) == (a["support_faces"], a["load_faces"]):
                rows[-1]["label"] += f", {label}"
            else:
                rows.append({"label": label, "support_faces": a["support_faces"],
                             "load_faces": a["load_faces"]})
        reason = f" ({data['reason']})" if data.get("reason") else ""
        info = _metric_line(sim.get("metrics")) if data.get("status") == "success" else []
        if data.get("error"):
            info.append(data["error"])
        out = dict(step=data.get("step_path") or first("step_path"),
                   force=data.get("load_force_n") or first("load_force_n"),
                   title=f"{name}: setup {data.get('status')}{reason}", info=info,
                   rows=rows or [{"label": "no face choice", "support_faces": [], "load_faces": []}])
    if not out["step"]:
        return None
    step = resolve_step(out["step"], folder)
    if step is None:
        return None
    return dict(step_path=step, rows=out["rows"], load_force_n=out["force"],
                title=out["title"], info=out["info"])


def render_record(path, out_path=None):
    path = pathlib.Path(path)
    spec = spec_from_record(path)
    if spec is None:
        return {"ok": False, "error": f"nothing to draw in {path} (no readable record or STEP file)"}
    return render(out_path=out_path or path.parent / RECORDS.get(path.name, "view.png"), **spec)


def find_records(root):
    """Record files under a folder. A setup record already covers the simulations inside it."""
    root = pathlib.Path(root)
    found = sorted(p for name in RECORDS for p in root.rglob(name))
    setups = {p.parent for p in found if p.name == "setup_record.json"}
    return [p for p in found
            if not (p.name == "sim_record.json" and setups & set(p.parents))]


def render_tree(root, out_dir=None, redo=False, skipped=None):
    """Draw every record under root that has no up-to-date picture. Returns (drawn, failed).
    skipped: a dict that remembers records with nothing to draw, so a watcher reports them once."""
    root = pathlib.Path(root)
    skipped = {} if skipped is None else skipped
    drawn = failed = 0
    pictures = []
    for rec in find_records(root):
        if out_dir:
            flat = "__".join(rec.parent.relative_to(root).parts) or root.resolve().name
            out = pathlib.Path(out_dir) / f"{flat}__{RECORDS[rec.name]}"
        else:
            out = rec.parent / RECORDS[rec.name]
        try:
            stamp = rec.stat().st_mtime
        except OSError:
            continue
        if not redo and out.exists() and out.stat().st_mtime >= stamp:
            pictures.append(out)
            continue
        if skipped.get(rec) == stamp:
            continue
        spec = spec_from_record(rec)
        if spec is None:
            skipped[rec] = stamp
            continue
        r = render(out_path=out, **spec)
        if r["ok"]:
            drawn += 1
            pictures.append(out)
            print("  wrote", out, flush=True)
        else:
            failed += 1
            skipped[rec] = stamp
            print(f"  could not draw {rec}: {r['error'][-300:]}", flush=True)
    if drawn:
        _write_index(pathlib.Path(out_dir) / "index.html" if out_dir else root / "views.html", pictures)
    return drawn, failed


def _write_index(path, pictures):
    items = []
    for p in sorted(pictures):
        rel = pathlib.Path(os.path.relpath(p, path.parent)).as_posix()
        items.append(f"<h3>{html.escape(rel)}</h3><img src='{quote(rel)}' loading=lazy style='max-width:100%'>")
    path.write_text("<!doctype html><meta charset=utf-8><title>part views</title>\n" + "\n".join(items))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="*", default=["runs"], help="STEP files, record files or folders")
    ap.add_argument("--support", type=int, nargs="+", default=[], help="face numbers (STEP file)")
    ap.add_argument("--load", type=int, nargs="+", default=[], help="face numbers (STEP file)")
    ap.add_argument("--force", type=float, nargs=3, metavar=("FX", "FY", "FZ"))
    ap.add_argument("--out", help="folder to put the pictures in")
    ap.add_argument("--redo", action="store_true", help="draw again even if a picture exists")
    ap.add_argument("--watch", action="store_true", help="keep drawing new records in the folders")
    a = ap.parse_args(argv)
    paths = [pathlib.Path(p) for p in a.paths]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        ap.error(f"not found: {', '.join(missing)}")
    folders = [p for p in paths if p.is_dir()]
    if a.watch and not folders:
        ap.error("--watch needs a folder")
    drawn = failed = 0
    skipped = {}
    for p in paths:
        if p.is_dir():
            d, f = render_tree(p, a.out, a.redo, skipped)
            drawn, failed = drawn + d, failed + f
            continue
        if p.suffix.lower() in (".step", ".stp"):
            out = pathlib.Path(a.out) / f"{p.stem}.png" if a.out else p.with_suffix(".png")
            r = render(p, out, a.support, a.load, a.force, title=str(p))
        else:
            r = render_record(p, pathlib.Path(a.out) / f"{p.resolve().parent.name}.png" if a.out else None)
        drawn, failed = drawn + r["ok"], failed + (not r["ok"])
        print("  wrote " + r["path"] if r["ok"] else f"  could not draw {p}: {r['error'][-500:]}")
    if a.watch:
        print("watching, Ctrl+C to stop", flush=True)
        try:
            while True:
                time.sleep(10)
                for p in folders:
                    render_tree(p, a.out, False, skipped)
        except KeyboardInterrupt:
            return 0
    print(f"{drawn} new pictures, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
