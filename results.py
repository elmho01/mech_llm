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


def parse_frd_stress(path):
    """Nodal stresses from a CalculiX .frd file: (node ids, array of 6 components)."""
    ids, rows, inside = [], [], False
    with open(path) as f:
        for line in f:
            if line.startswith(" -4"):
                inside = line.split()[1] == "STRESS"
            elif inside and line.startswith(" -1"):     # fixed width: id is 10 wide, values 12
                ids.append(int(line[3:13]))
                rows.append([float(line[13 + 12 * k:25 + 12 * k]) for k in range(6)])
            elif inside and line.startswith(" -3"):
                break
    return np.array(ids, dtype=int), np.array(rows, dtype=float)


def von_mises(s):
    """s has columns sxx, syy, szz and the three shears (their order does not matter)."""
    sxx, syy, szz, s1, s2, s3 = s.T
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                   + 3 * (s1 ** 2 + s2 ** 2 + s3 ** 2))


def near_points(xyz, targets, radius, chunk=2000):
    """True for each point of xyz closer than `radius` to any target point."""
    near = np.zeros(len(xyz), dtype=bool)
    lo, hi = targets.min(axis=0) - radius, targets.max(axis=0) + radius
    cand = np.flatnonzero(((xyz >= lo) & (xyz <= hi)).all(axis=1))
    for k in range(0, len(cand), chunk):
        idx = cand[k:k + chunk]
        p = xyz[idx]
        t = targets[((targets >= p.min(axis=0) - radius) & (targets <= p.max(axis=0) + radius)).all(axis=1)]
        if len(t):
            d2 = ((p[:, None, :] - t[None, :, :]) ** 2).sum(axis=2)
            near[idx] = (d2 < radius ** 2).any(axis=1)
    return near


def compute_metrics(dat_path, frd_path, nodes_path, material, cad_volume_mm3, load_force_n,
                    singular_radius_mm=3.0, eq_tol=1e-3):
    """Metrics and checks from the files of a CalculiX run."""
    sec = parse_dat(dat_path)
    needed = [("displacements", "NALL"), ("displacements", "LOAD"),
              ("stresses", "EALL"), ("total force", "SUPPORT")]
    missing = [k for k in needed if k not in sec]
    if missing:
        return {"ok": False, "error": f"missing results sections: {missing}"}
    ids, stress = parse_frd_stress(frd_path)
    return metrics_from_fields(
        sec[("displacements", "NALL")][:, 1:4], sec[("displacements", "LOAD")][:, 1:4],
        sec[("total force", "SUPPORT")][0], sec[("stresses", "EALL")][:, 2:8], ids, stress,
        nodes_path, material, cad_volume_mm3, load_force_n, singular_radius_mm, eq_tol)


def metrics_from_fields(u_all, u_load, reaction, ip_stress, node_ids, node_stress, nodes_path,
                        material, cad_volume_mm3, load_force_n, singular_radius_mm=3.0, eq_tol=1e-3):
    """Metrics and checks from solver results, whichever solver made them.
    u_all, u_load: displacement of every node and of the load nodes (n x 3). reaction: total support
    force (3). ip_stress: stress at the integration points (m x 6). node_ids, node_stress: stress at
    the nodes (n, n x 6). Stress columns: the three normal components, then the three shears."""
    F = np.array(load_force_n, dtype=float)
    F_mag = np.linalg.norm(F)

    # Equilibrium comes first: if the support reactions do not cancel the applied
    # force, none of the other numbers can be trusted. "not <=" also catches NaN.
    rf = np.array(reaction, dtype=float)
    residual = np.linalg.norm(rf + F) / F_mag
    if not residual <= eq_tol:
        return {"ok": False, "error": f"equilibrium check failed: residual {residual:.2e} exceeds {eq_tol}; "
                                      f"applied {F.tolist()} N, support reaction {rf.tolist()} N. "
                                      "Check that the supports block every direction the load acts in."}

    # Largest movement of any node (columns: node id, ux, uy, uz).
    if not np.isfinite(u_all).all():
        return {"ok": False, "error": "displacements contain NaN or infinity"}
    max_disp = np.linalg.norm(u_all, axis=1).max()

    # Stiffness: force divided by how far the load face moves ALONG the force.
    delta = (u_load @ (F / F_mag)).mean()            # average over the load face's nodes
    stiffness = F_mag / delta if delta > 0 else None

    # Spread of integration-point stresses (columns: elem, point, sxx..syz).
    p99 = np.percentile(von_mises(ip_stress), 99)

    # Nodal stresses. A held face produces a stress singularity along its boundary:
    # the value there grows without limit as the mesh is refined. The design stress
    # is therefore the largest value at least singular_radius_mm from every support
    # node. The distance is in mm, so it is the same at every mesh fidelity.
    ids, stress = node_ids, node_stress
    if not len(ids):
        return {"ok": False, "error": "no nodal stresses in the results"}
    n = np.load(nodes_path)
    row = {int(i): k for k, i in enumerate(n["ids"])}
    xyz = n["xyz"][[row[int(i)] for i in ids]]
    support = n["xyz"][[row[int(i)] for i in n["support"]]]
    vm = von_mises(stress)
    if not np.isfinite(vm).all():
        return {"ok": False, "error": "stresses contain NaN or infinity"}
    keep = ~near_points(xyz, support, singular_radius_mm) if singular_radius_mm > 0 else np.ones(len(vm), bool)
    if not keep.any():
        return {"ok": False, "error": f"every node is within {singular_radius_mm} mm of a support; "
                                      "no region is left to evaluate stress"}
    peak = vm.max()
    design = vm[keep].max()
    if not design > 0:
        return {"ok": False, "error": "design stress is zero"}
    excluded = 1 - keep.mean()

    warnings = []
    if excluded > 0.5:
        warnings.append(f"{excluded:.0%} of nodes lie within {singular_radius_mm} mm of a support")
    if peak > 2 * design:
        warnings.append(f"peak stress next to a support is {peak / design:.1f}x the design stress")

    return {"ok": True, "warnings": warnings,
            "metrics": {
                "mass_t": cad_volume_mm3 * material["density_t_mm3"],
                "max_disp_mm": float(max_disp),
                "stiffness_n_per_mm": None if stiffness is None else float(stiffness),
                "peak_stress_mpa": float(peak),
                "design_stress_mpa": float(design),
                "stress_p99_mpa": float(p99),
                "excluded_node_fraction": float(excluded),
                "safety_factor": float(material["yield_mpa"] / design),
                "equilibrium_residual": float(residual)}}
