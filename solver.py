# solver.py
import subprocess, pathlib, time, os

def run_ccx(inp_path, timeout_s=300, ccx_cmd="ccx", n_cpus=1):
    inp = pathlib.Path(inp_path).resolve()
    dat, frd = inp.with_suffix(".dat"), inp.with_suffix(".frd")

    # Delete any old results first. Otherwise, if ccx failed quietly, we
    # would read the previous run's file and report its numbers as new.
    dat.unlink(missing_ok=True)
    frd.unlink(missing_ok=True)

    # OMP_NUM_THREADS: how many CPU threads ccx may use. The equation solver is held to one thread: with 4 threads
    # it returned wrong results (support reactions that did not balance the load) in 10 of 200 solves of one deck,
    # and in 0 of 200 with this variable set to 1.
    env = dict(os.environ, OMP_NUM_THREADS=str(n_cpus), CCX_NPROC_EQUATION_SOLVER="1")

    t0 = time.time()
    try:
        # ccx wants the job name without ".inp", and writes its output files
        # into the current folder, so we run it from the input file's folder.
        p = subprocess.run([ccx_cmd, inp.stem], cwd=inp.parent, env=env,
                           capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ok": False, "stage": "solve", "error": f"timeout after {timeout_s}s"}
    except FileNotFoundError:
        return {"ok": False, "stage": "solve", "error": f"'{ccx_cmd}' not found on PATH"}
    solve_s = round(time.time() - t0, 2)

    # Three separate signs of failure: a bad exit code, an *ERROR line, or a
    # missing "Job finished" line.
    text = p.stdout + p.stderr
    if p.returncode != 0 or "*ERROR" in text or "Job finished" not in p.stdout:
        return {"ok": False, "stage": "solve", "error": text[-1500:], "solve_s": solve_s}
    return {"ok": True, "stage": "solve", "solve_s": solve_s, "dat_path": str(dat), "frd_path": str(frd)}