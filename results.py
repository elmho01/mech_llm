# results.py
import pathlib, re
import numpy as np


def parse_dat(path):
    """Read a CalculiX .dat file into {(kind, set_name): array of rows}."""
    lines = pathlib.Path(path).read_text().splitlines()
    sections, i = {}, 0
    while i < len(lines):
        line = lines[i].strip()
        m = re.search(r"set (\w+) and time", line)       # header lines end like "... set LOAD and time ..."
        if m and line.split()[0] in ("displacements", "stresses", "total"):
            kind = "total force" if line.startswith("total") else line.split()[0]
            i += 1
            while i < len(lines) and not lines[i].strip():   # skip the blank line after the header
                i += 1
            rows = []
            while i < len(lines) and lines[i].strip():       # data rows continue until the next blank line
                rows.append([float(x) for x in lines[i].split()])
                i += 1
            sections[(kind, m.group(1))] = np.array(rows)
        else:
            i += 1
    return sections


def compute_metrics(dat_path, material, cad_volume_mm3, load_force_n, eq_tol=1e-3):
    sec = parse_dat(dat_path)
    needed = [("displacements", "NALL"), ("displacements", "LOAD"),
              ("stresses", "EALL"), ("total force", "SUPPORT")]
    missing = [k for k in needed if k not in sec]
    if missing:
        return {"ok": False, "error": f"missing results sections: {missing}"}

    # Largest movement of any node (columns: node id, ux, uy, uz).
    u_all = sec[("displacements", "NALL")][:, 1:4]
    max_disp = np.linalg.norm(u_all, axis=1).max()

    # Stiffness: force divided by how far the load face moves ALONG the force.
    F = np.array(load_force_n, dtype=float)
    F_mag = np.linalg.norm(F)
    u_load = sec[("displacements", "LOAD")][:, 1:4]
    delta = (u_load @ (F / F_mag)).mean()            # average over the load face's nodes
    stiffness = F_mag / delta if delta > 0 else None

    # Von Mises stress at every integration point (columns: elem, point, sxx..syz).
    sxx, syy, szz, sxy, sxz, syz = sec[("stresses", "EALL")][:, 2:8].T
    vm = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                 + 3 * (sxy ** 2 + sxz ** 2 + syz ** 2))
    peak = vm.max()
    p99 = np.percentile(vm, 99)       # ignores the worst 1%, which shows how much a few spike elements matter

    # Equilibrium: the support reactions should cancel the applied force.
    rf = sec[("total force", "SUPPORT")][0]
    residual = np.linalg.norm(rf + F) / F_mag

    warnings = []
    if residual > eq_tol:
        warnings.append(f"equilibrium residual {residual:.2e} exceeds {eq_tol}")

    return {"ok": True, "warnings": warnings,
            "metrics": {
                "mass_t": cad_volume_mm3 * material["density_t_mm3"],
                "max_disp_mm": float(max_disp),
                "stiffness_n_per_mm": None if stiffness is None else float(stiffness),
                "peak_stress_mpa": float(peak),
                "stress_p99_mpa": float(p99),
                "safety_factor": float(material["yield_mpa"] / peak),
                "equilibrium_residual": float(residual)}}