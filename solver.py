"""Runs CalculiX (ccx) on an input deck. Its measured CPU time goes to the ledger (runner.run_measured)."""
import os
import pathlib
import subprocess
import time

from runner import run_measured


def run_ccx(inp_path, timeout_s=300, ccx_cmd="ccx", n_cpus=1):
    inp = pathlib.Path(inp_path).resolve()
    dat, frd = inp.with_suffix(".dat"), inp.with_suffix(".frd")

    # delete old results first: if ccx failed quietly we would read the previous run's file as new numbers
    dat.unlink(missing_ok=True)
    frd.unlink(missing_ok=True)

    # OMP_NUM_THREADS: how many CPU threads ccx may use. The equation solver is held to one thread: with 4 threads
    # it returned wrong results (support reactions that did not balance the load) in 10 of 200 solves of one deck,
    # and in 0 of 200 with this variable set to 1.
    env = dict(os.environ, OMP_NUM_THREADS=str(n_cpus), CCX_NPROC_EQUATION_SOLVER="1")

    t0 = time.time()
    try:
        # ccx wants the job name without ".inp" and writes its output into the current folder: run it there
        p = run_measured([ccx_cmd, inp.stem], role="ccx", cwd=inp.parent, env=env, timeout_s=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ok": False, "stage": "solve", "error": f"timeout after {timeout_s}s"}
    except FileNotFoundError:
        return {"ok": False, "stage": "solve", "error": f"'{ccx_cmd}' not found on PATH"}
    solve_s = round(time.time() - t0, 2)

    # three signs of failure: a bad exit code, an *ERROR line, or no "Job finished" line
    text = p.stdout + p.stderr
    if p.returncode != 0 or "*ERROR" in text or "Job finished" not in p.stdout:
        return {"ok": False, "stage": "solve", "error": text[-1500:], "solve_s": solve_s}
    return {"ok": True, "stage": "solve", "solve_s": solve_s, "dat_path": str(dat), "frd_path": str(frd)}
