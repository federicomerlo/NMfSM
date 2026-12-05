import glob
import os
import re
from multiprocessing import Pool

import numpy as np

from positive_saw import (vertical_walk, flat_walk, run_mc,
                          LOCAL_MOVES, NONLOCAL_MOVES)
from equi import _resolve





def point_path(out, N, K):
    return os.path.join(out, f"N{N}_K{K:.5f}.npz")


def load_run(path):
    """loads a point and creates a dict with m, m2, rg_par2, rg_perp2, walk_final, N, K, M, equilib."""
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    d["m"] = d["m"].astype(np.int64)
    d["m2"] = d["m"].astype(float) ** 2
    for k in ("N", "M", "equilib", "seed"):
        d[k] = int(d[k])
    d["K"] = float(d["K"])
    d["start"] = str(d["start"])
    return d


def list_runs(folder="data"):
    """ordered list of (N, K, path) for all points in the folder."""
    runs = []
    for p in glob.glob(os.path.join(folder, "N*_K*.npz")):
        mt = re.match(r"N(\d+)_K(-?[\d.]+)\.npz$", os.path.basename(p))
        if mt:
            runs.append((int(mt.group(1)), float(mt.group(2)), p))
    return sorted(runs)


def find_run(folder, N, K, tol=1e-5):
    for n, k, p in list_runs(folder):
        if n == N and abs(k - K) < tol:
            return p
    raise FileNotFoundError(f"no run for N={N}, K={K} in {folder}")


##########################################################################################################################
##########################################################################################################################
##########################################################################################################################


def _run_point(args):
    """run a single point (N, K)."""
    N, K, M, equilib, start, seed, out = args
    walk0 = vertical_walk(N) if start == "vertical" else flat_walk(N)
    ss = np.random.SeedSequence([seed, N, int(round(K * 1e6))])
    r = run_mc(walk0, M, K, LOCAL_MOVES, NONLOCAL_MOVES, equilib=equilib, seed=ss)
    path = point_path(out, N, K)
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, m=r["m"], rg_par2=r["rg_par2"], rg_perp2=r["rg_perp2"],
                        walk_final=r["walk_final"], N=N, K=K, M=M,
                        equilib=equilib, seed=seed, start=start)
    os.replace(tmp, path)
    return N, K, float(np.mean(r["m"]))



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################



def run_grid(N_list, K_list, M, equilib, out="data", start="vertical",
             seed=1234, n_proc=None, overwrite=False, verbose=True):
    os.makedirs(out, exist_ok=True)
    tasks = []
    for N in N_list:
        for K in K_list:
            N, K = int(N), float(K)
            if not overwrite and os.path.exists(point_path(out, N, K)):
                if verbose:
                    print(f"skipped existing: N={N}, K={K:g}")
                continue
            tasks.append((N, K, _resolve(M, N, K), _resolve(equilib, N, K),
                          start, seed, out))
    tasks.sort(key=lambda t: -(t[0] * (t[2] + t[3])))
    if verbose:
        print(f"{len(tasks)} to simulate")
    def _report(i, r):
        if verbose:
            print(f"[{i}/{len(tasks)}] N={r[0]} K={r[1]:g}  <m>={r[2]:.3f}", flush=True)
    if n_proc == 1:
        for i, t in enumerate(tasks, 1):
            _report(i, _run_point(t))
    else:
        with Pool(n_proc) as pool:
            for i, r in enumerate(pool.imap_unordered(_run_point, tasks), 1):
                _report(i, r)


