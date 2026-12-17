# harnesses/gpu_harness.py
"""Linear static solve of a deck written by inp_harness.py, using torch-fem: the stiffness matrix is built on the
CPU and solved by conjugate gradients on the GPU (Jacobi preconditioner), or on the CPU with several threads and a
multigrid preconditioner (torch-fem's "amg", built with pyamg). Run by gpu_solver with the python that has torch
and torch-fem.

Arguments: job.inp, output .npz, number of CPU threads, device (cuda or cpu; cuda when left out).

The last printed line reports the GPU time (gpu_solve_s): the time spent inside torch-fem's linear solver on the
card (moving the system to it and the CG iterations), not the assembly on the CPU or starting torch. 0 on the CPU.
"""
import json, sys, time

import numpy as np

# The two corners of each mid-edge node (local nodes 4 to 9). CalculiX and torch-fem order them alike.
MID_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
CG_TOL = 1e-10


def read_deck(path):
    """Mesh, material, supports and nodal forces from the deck. Nodes no element uses are dropped."""
    nodes, elems, nsets, elastic, bounds, cloads = [], [], {}, None, [], []
    key, name = None, None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("**"):
                continue
            if line.startswith("*"):
                parts = [p.strip() for p in line.split(",")]
                key = parts[0].upper()
                if key == "*NSET":
                    name = parts[1].split("=")[1]
                    nsets[name] = []
                continue
            v = [x.strip() for x in line.split(",") if x.strip()]
            if key == "*NODE":
                nodes.append(v)
            elif key == "*ELEMENT":
                elems.append(v[1:])
            elif key == "*NSET":
                nsets[name] += v
            elif key == "*ELASTIC":
                elastic = (float(v[0]), float(v[1]))
            elif key == "*BOUNDARY":
                bounds.append((v[0], int(v[1])))
            elif key == "*CLOAD":
                cloads.append((int(v[0]), int(v[1]), float(v[2])))

    nodes = np.array(nodes, dtype=float)
    ids = nodes[:, 0].astype(np.int64)
    order = np.argsort(ids)
    ids, xyz = ids[order], nodes[order, 1:4]
    conn = np.array(elems, dtype=np.int64)
    if conn.ndim != 2 or conn.shape[1] != 10:
        raise ValueError("expected 10-node tetrahedra (C3D10)")
    used, inverse = np.unique(conn, return_inverse=True)
    xyz = xyz[np.searchsorted(ids, used)]
    conn = inverse.reshape(-1, 10)

    def local(set_name):
        members = np.array(nsets[set_name], dtype=np.int64)
        return np.searchsorted(used, members[np.isin(members, used)])

    fixed = np.zeros((len(used), 3), dtype=bool)
    for set_name, dof in bounds:
        fixed[local(set_name), dof - 1] = True
    forces = np.zeros((len(used), 3))
    for nid, dof, value in cloads:
        k = np.searchsorted(used, nid)
        if k >= len(used) or used[k] != nid:
            raise ValueError(f"load on node {nid}, which no element uses")
        forces[k, dof - 1] += value
    return {"ids": used, "xyz": xyz, "conn": conn, "fixed": fixed, "forces": forces,
            "load": local("LOAD"), "E": elastic[0], "nu": elastic[1]}


def nodal_stress(ip_stress, conn, ipoints, n_nodes):
    """Nodal stresses the way CalculiX makes them for 10-node tets (extrapolate.f): in each element
    the values at the integration points are extrapolated linearly to the 4 corners, a mid-edge node
    gets the mean of its two corners, and each node takes the plain average over the elements that
    share it. ip_stress has shape (points, elements, 6)."""
    at_points = np.column_stack([1 - ipoints.sum(axis=1), ipoints])    # corner shape functions at each point
    corner = np.einsum("ci,iek->eck", np.linalg.inv(at_points), ip_stress)
    mid = np.stack([(corner[:, a] + corner[:, b]) / 2 for a, b in MID_EDGES], axis=1)
    values = np.concatenate([corner, mid], axis=1).reshape(-1, 6)
    nodes = conn.ravel()
    total = np.stack([np.bincount(nodes, values[:, k], n_nodes) for k in range(6)], axis=1)
    return total / np.bincount(nodes, minlength=n_nodes)[:, None]


def time_linear_solves(torch):
    """Wrap torch-fem's sparse_solve (torch-fem 0.15: every linear solve of Solid.solve goes through it, looked up
    by name in torchfem.sparse) so each call's time is added to the returned list. The GPU is synchronised
    before and after, so the time is the card's work, not only the launch of it. Returns None when this
    torch-fem has no sparse_solve; gpu_solver then charges the subprocess's wall time instead."""
    import torchfem.sparse as sparse
    original = getattr(sparse, "sparse_solve", None)
    if original is None:
        return None
    spent = []

    def timed(*args, **kwargs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            torch.cuda.synchronize()
            spent.append(time.perf_counter() - t0)

    sparse.sparse_solve = timed
    return spent


def main():
    inp, out, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
    device = sys.argv[4] if len(sys.argv) > 4 else "cuda"

    import torch
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(threads)
    from torchfem import Solid
    from torchfem.materials import IsotropicElasticity3D

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("no CUDA GPU")
    solves = time_linear_solves(torch) if device == "cuda" else None
    d = read_deck(inp)
    model = Solid(torch.from_numpy(d["xyz"]), torch.from_numpy(d["conn"]),
                  IsotropicElasticity3D(d["E"], d["nu"]))
    model.forces = torch.from_numpy(d["forces"])
    model.constraints = torch.from_numpy(d["fixed"])
    u, f, stress, _, _ = model.solve(method="cg", preconditioner="jacobi" if device == "cuda" else "amg",
                                     stol=CG_TOL, device=device, aggregate_integration_points=False)

    u = u.cpu().numpy()
    reaction = (f.cpu().numpy() * d["fixed"]).sum(axis=0)
    # (points, elements, 3, 3) -> (points, elements, 6): xx, yy, zz, xy, xz, yz
    six = stress.cpu().numpy()[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    ipoints = model.etype.ipoints.cpu().numpy()
    np.savez(out, u=u, u_load=u[d["load"]], reaction=reaction, ip_stress=six.reshape(-1, 6),
             node_ids=d["ids"], node_stress=nodal_stress(six, d["conn"], ipoints, len(d["ids"])))

    # The LAST printed line is the report that run_gpu() reads back.
    # gpu_solve_s None (no timed solve): gpu_solver falls back to the wall time
    if device == "cuda":
        print(json.dumps({"peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                          "gpu_solve_s": round(sum(solves), 3) if solves else None}))
    else:
        print(json.dumps({"peak_gpu_mb": 0, "gpu_solve_s": 0.0}))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:                      # one short line: it ends up in the result record
        print(f"{type(e).__name__}: {str(e)[:300]}", file=sys.stderr)
        sys.exit(1)
