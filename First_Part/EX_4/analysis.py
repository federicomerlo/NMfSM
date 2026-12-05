import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from ex_5_analysis_fun_part_1 import autocorrelation
from main_run import load_run, list_runs

OBS = ("m", "m2", "rg_par2", "rg_perp2")



def tau_from_1e(rho):
    """
    Find the first point in which rho(t_star) = 1/e.
    Outputs tau = 2 * t_star
    """
    rho = np.asarray(rho, dtype=float)
    threshold = np.exp(-1)
    crossings = np.where(rho[1:] <= threshold)[0]
    if len(crossings) == 0:
        return np.nan, np.nan
    i = crossings[0] + 1
    y0 = rho[i - 1]
    y1 = rho[i]
    if y1 == y0:
        t_star = float(i)
    else:
        t_star = (i - 1) + (threshold - y0) / (y1 - y0)
    tau = 2.0 * t_star

    return t_star, tau



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################



def block_lengths(M, n_min_blocks=10, n_points=60):
    l_max = max(2, M // n_min_blocks)
    return np.unique(np.linspace(1, l_max, n_points).astype(int))


def block_curve(x, stat, lengths=None, n_min_blocks=10):
    """
    for every l: k = M//l blocks, v_i = stat(block_i),
    sigma(l) = sqrt(var(v)/k).
    """
    x = np.asarray(x, float)
    if lengths is None:
        lengths = block_lengths(len(x), n_min_blocks)
    ls, sig = [], []
    for l in lengths:
        k = len(x) // l
        if k < 2:
            continue
        v = stat(x[:k * l].reshape(k, l))
        ls.append(l)
        sig.append(np.sqrt(np.var(v) / k))
    return np.asarray(ls), np.asarray(sig)


def mean_stat(blocks):
    return blocks.mean(axis=1)


def make_chi_stat(N):
    """chi_i = (<m^2>_i - <m>_i^2)/N."""
    return lambda blocks: blocks.var(axis=1) / N


def _saturation(l, d, tau):
    return d * (1.0 - np.exp(-l / tau))


def plateau_fit(l, sigma):
    """
    Fit sigma(l) = d (1 - exp(-l/tau)). 
    Output:
    dict: plateau, tau_fit, ok  (ok = fit successful and tau_fit < l_max/2).
    """
    pos = np.isfinite(sigma) & (sigma > 0)
    l, s = l[pos], sigma[pos]
    fallback = {"plateau": float(np.mean(s[-max(1, len(s) // 4):])) if len(s) else np.nan,
                "tau_fit": np.nan, "ok": False}
    if len(s) < 4:
        return fallback
    try:
        popt, _ = curve_fit(_saturation, l, s, p0=[s.max(), l[len(l) // 4]],
                            bounds=([0, 1e-10], [np.inf, np.inf]), maxfev=20000)
    except (RuntimeError, ValueError):
        return fallback
    d, tau = popt
    return {"plateau": float(d), "tau_fit": float(tau), "ok": bool(tau < l[-1] / 2)}


##########################################################################################################################
##########################################################################################################################
##########################################################################################################################


def analyze_series(run, obs=OBS):
    """Analysis of a series."""
    N, K = run["N"], run["K"]
    rec = {"N": N, "K": K, "M": run["M"], "burn_in": run["burn_in"]}
    tmax = 0.0
    for o in obs:
        x = np.asarray(run[o], float)
        rec[f"{o}_mean"] = float(x.mean())
        try:
            rho = autocorrelation(x)
        except ValueError:
            rec.update({f"{o}_err": 0.0, f"{o}_tau_auto": np.nan,
                        f"{o}_tau_block": np.nan, f"{o}_ok": True})
            continue
        _, tau = tau_from_1e(rho)
        l, s = block_curve(x, mean_stat)
        fit = plateau_fit(l, s)
        rec[f"{o}_err"] = fit["plateau"]
        rec[f"{o}_tau_auto"] = tau
        rec[f"{o}_tau_block"] = fit["tau_fit"]
        rec[f"{o}_ok"] = fit["ok"]
        if np.isfinite(tau):
            tmax = max(tmax, tau)
    m = np.asarray(run["m"], float)
    rec["chi"] = float((np.mean(m ** 2) - np.mean(m) ** 2) / N)
    l, s = block_curve(m, make_chi_stat(N))
    fit = plateau_fit(l, s)
    rec["chi_err"] = fit["plateau"]
    rec["chi_tau_block"] = fit["tau_fit"]
    rec["chi_ok"] = fit["ok"]
    rec["M_over_tau_max"] = run["M"] / tmax if tmax > 0 else np.nan
    return rec



def _analyze_path(path):
    return analyze_series(load_run(path))



def analyze_folder(folder="data", results_csv="analysis/results.csv",
                   overwrite=False, n_proc=1, verbose=True):
    """
    Analyse the run in 'folder'; skips points already in the CSV.
    Output: ordered DataFrame fro (N, K).
    """
    old = pd.read_csv(results_csv) if (os.path.exists(results_csv) and not overwrite) else None
    todo = []
    for N, K, p in list_runs(folder):
        if old is not None:
            hit = old[(old.N == N) & (np.isclose(old.K, K, atol=1e-5))]
            if len(hit):
                with np.load(p) as f:
                    if int(f["M"]) == int(hit.iloc[0].M):
                        continue
        todo.append(p)
    if verbose:
        print(f"{len(todo)} run da analizzare")

    if n_proc == 1 or len(todo) <= 1:
        recs = [_analyze_path(p) for p in todo]
    else:
        with Pool(n_proc) as pool:
            recs = pool.map(_analyze_path, todo)

    df = pd.DataFrame(recs)
    if old is not None:
        if len(df):
            new_keys = {(r["N"], round(r["K"], 6)) for r in recs}
            keep = old[[(n, round(k, 6)) not in new_keys
                        for n, k in zip(old.N, old.K)]]
            df = pd.concat([keep, df], ignore_index=True)
        else:
            df = old
    df = df.sort_values(["N", "K"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(results_csv) or ".", exist_ok=True)
    df.to_csv(results_csv, index=False)

    if verbose and len(df):
        bad = df[~(df[[f"{o}_ok" for o in OBS] + ["chi_ok"]].all(axis=1))]
        short = df[df.M_over_tau_max < 50]
        if len(bad):
            print(f"{len(bad)} points with *_ok = False")
        if len(short):
            print(f"{len(short)} points with M/tau_auto < 50.")
    return df



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################



def estimate_Kc(df, n_side=2, n_boot=500, seed=0):
    """
    fro every N: K of the maximum value of registered chi (argmax) and K of the vertex of the
    parabol fitting the 2*n_side+1 points around argmax.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for N, g in df.groupby("N"):
        g = g.sort_values("K")
        K, c, e = g.K.values, g.chi.values, np.maximum(g.chi_err.values, 1e-12)
        i = int(np.argmax(c))
        lo, hi = max(0, i - n_side), min(len(K), i + n_side + 1)
        Kw, cw, ew = K[lo:hi], c[lo:hi], e[lo:hi]

        def vertex(y):
            if len(Kw) < 3:
                return np.nan
            a, b, _ = np.polyfit(Kw, y, 2, w=1 / ew)
            if a >= 0:
                return np.nan
            v = -b / (2 * a)
            return v if Kw[0] <= v <= Kw[-1] else np.nan

        v0 = vertex(cw)
        boots = np.array([vertex(cw + rng.normal(0, ew)) for _ in range(n_boot)])
        boots = boots[np.isfinite(boots)]
        rows.append({"N": N, "K_argmax": K[i], "chi_max": c[i],
                     "K_parab": v0, "K_parab_err": boots.std() if len(boots) > 2 else np.nan})
    return pd.DataFrame(rows)
