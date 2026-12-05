import json
import os
import pickle
from multiprocessing import Pool
import matplotlib.pyplot as plt

import numpy as np

from positive_saw import (vertical_walk, flat_walk, run_mc,
                          LOCAL_MOVES, NONLOCAL_MOVES)

OBS = ("m", "m2", "rg_par2", "rg_perp2")
OBS_LABELS = {"m": r"$m$", "m2": r"$m^2$",
              "rg_par2": r"$R^2_{g,\parallel}$",
              "rg_perp2": r"$R^2_{g,\perp}$"}
START_COLORS = {"vertical": "C0", "flat": "C3"}


def make_points(N_list, K_list):
    return [(int(N), float(K)) for N in N_list for K in K_list]


def _resolve(spec, N, K):
    if callable(spec):
        return int(spec(N, K))
    if isinstance(spec, dict):
        return int(spec[(N, K)] if (N, K) in spec else spec[N])
    return int(spec)



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################



def log_edges(M, n_bins):
    return np.unique(np.round(np.logspace(0, np.log10(M + 1), n_bins + 1)).astype(int))


def _run_replica(args):
    idx, N, K, M, start, seed, n_bins = args
    walk0 = vertical_walk(N) if start == "vertical" else flat_walk(N)
    r = run_mc(walk0, M, K, LOCAL_MOVES, NONLOCAL_MOVES, burn_in=0, seed=seed)
    m = r["m"].astype(float)
    series = {"m": m, "m2": m ** 2, "rg_par2": r["rg_par2"], "rg_perp2": r["rg_perp2"]}
    edges = log_edges(M, n_bins)
    binned = {o: np.array([series[o][e0:e1].mean()
                           for e0, e1 in zip(edges[:-1], edges[1:])]) for o in OBS}
    return idx, binned


def run_equi(points, M, n_rep=8, starts=("vertical", "flat"), n_bins=40,
               seed=2024, n_proc=None, verbose=True):
    """
    points : list of (N, K).
    M : int, dict {N: M} or function (N, K) -> M.
    output: {(N, K): res}, with
      res = {"N","K","M","n_rep","starts","edges","binned": {start: {obs: (n_rep, n_bins)}}}
    """
    tasks, meta = [], []
    for (N, K) in points:
        Mi = _resolve(M, N, K)
        for si, st in enumerate(starts):
            for r in range(n_rep):
                ss = np.random.SeedSequence([seed, N, int(round(K * 1e6)), si, r])
                tasks.append((len(tasks), N, float(K), Mi, st, ss, n_bins))
                meta.append((N, float(K), st, r))
    order = sorted(tasks, key=lambda t: -(t[1] * t[3]))
    out = [None] * len(tasks)
    done = 0
    def _store(item):
        nonlocal done
        i, b = item
        out[i] = b
        done += 1
        if verbose:
            print(f"\rrepliche completate: {done}/{len(tasks)}", end="", flush=True)
    if n_proc == 1:
        for t in order:
            _store(_run_replica(t))
    else:
        with Pool(n_proc) as pool:
            for item in pool.imap_unordered(_run_replica, order):
                _store(item)
    if verbose:
        print()
    results = {}
    for (N, K) in points:
        Mi = _resolve(M, N, K)
        binned = {st: {o: [] for o in OBS} for st in starts}
        for i, (n, k, st, r) in enumerate(meta):
            if n == N and k == float(K):
                for o in OBS:
                    binned[st][o].append(out[i][o])
        binned = {st: {o: np.array(v) for o, v in d.items()} for st, d in binned.items()}
        results[(N, float(K))] = {"N": N, "K": float(K), "M": Mi, "n_rep": n_rep,
                                  "starts": tuple(starts), "edges": log_edges(Mi, n_bins),
                                  "binned": binned}
    return results



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################



def binned_curves(res, obs):
    edges = res["edges"]
    t = 0.5 * (edges[:-1] + edges[1:] - 1)
    curves = {}
    for st in res["starts"]:
        b = res["binned"][st][obs]
        curves[st] = (b.mean(axis=0), b.std(axis=0, ddof=1) / np.sqrt(b.shape[0]))
    return t, curves



def convergence_time(res, obs, nsigma=3.0):
    """
    First time t_c after which means are compatible: |media_1 - media_2| <= nsigma * sig_comb
    sig_comb = sqrt(sig_1^2 + sig_2^2)
    None if the means don't converge.
    """
    if len(res["starts"]) < 2:
        return None
    t, curves = binned_curves(res, obs)
    (m1, s1), (m2, s2) = (
        curves[st] for st in res["starts"][:2]
    )
    sig = np.sqrt(s1**2 + s2**2)
    tol = nsigma * sig
    ok = np.abs(m1 - m2) <= tol
    if not ok[-1]:
        return None
    bad = np.where(~ok)[0]
    first_ok = 0 if len(bad) == 0 else bad[-1] + 1
    return int(res["edges"][first_ok])



def equi_estimate(res, nsigma=3.0):
    """Record {N, K, M, tc: {obs: t_c|None}, burn_in: max|None}."""
    tc = {o: convergence_time(res, o, nsigma) for o in OBS}
    worst = None if any(v is None for v in tc.values()) else max(tc.values())
    return {"N": res["N"], "K": res["K"], "M": res["M"], "tc": tc, "burn_in": worst}



def equi_table(results, nsigma=3.0, verbose=True):
    table = [equi_estimate(results[k], nsigma) for k in sorted(results)]
    if verbose:
        for r in table:
            s = "  ".join(f"{o}={r['tc'][o] if r['tc'][o] is not None else 'NO'}" for o in OBS)
            b = r["burn_in"] if r["burn_in"] is not None else "n.d. -> allungare M"
            print(f"N={r['N']:<4d} K={r['K']:<8g} burn_in={b}   [{s}]")
    return table



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################



def save_table(table, path="tau_eq.json"):
    old = load_table(path) if os.path.exists(path) else []
    d = {(r["N"], round(r["K"], 6)): r for r in old}
    for r in table:
        d[(r["N"], round(r["K"], 6))] = r
    merged = [d[k] for k in sorted(d)]
    with open(path, "w") as f:
        json.dump(merged, f, indent=1)
    return merged


def load_table(path="tau_eq.json"):
    with open(path) as f:
        return json.load(f)


def save_results(results, path="equi_res.pkl"):
    old = {}
    if os.path.exists(path):
        with open(path, "rb") as f:
            old = pickle.load(f)
    old.update(results)
    with open(path, "wb") as f:
        pickle.dump(old, f)


def load_results(path="equi_res.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def equi_lookup(table, factor=2.0, warn=True):
    """
    returns a function f(N, K) -> equilibration time.
    """
    if isinstance(table, str):
        table = load_table(table)
    def f(N, K):
        rec = [r for r in table if r["N"] == N]
        if not rec:
            raise KeyError(f"no tau_eq in table for N={N}")
        r = min(rec, key=lambda r: abs(r["K"] - K))
        if abs(r["K"] - K) > 1e-9 and warn:
            print(f"WARNING: for (N={N}, K={K:g}) I use tau_eq of K={r['K']:g}")
        if r["burn_in"] is None:
            raise ValueError(f"tau_eq not defined for N={N}, K={r['K']:g}: increase M")
        return int(np.ceil(factor * r["burn_in"]))
    return f



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################



def plot_equilibration(res, nsigma=3.0, save=None, size=(11, 7)):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=size)
    for ax, obs in zip(axes.ravel(), OBS):
        t, curves = binned_curves(res, obs)
        for st in res["starts"]:
            mean, sem = curves[st]
            c = START_COLORS.get(st, None)
            ax.plot(t, mean, color=c, label=st)
            ax.fill_between(t, mean - sem, mean + sem, color=c, alpha=0.25)
        tc = convergence_time(res, obs, nsigma)
        if tc is not None:
            ax.axvline(tc, color="k", ls="--", lw=1, label=f"$t_c$ = {tc}")
        ax.set_xscale("log")
        ax.set_xlabel("step")
        ax.set_ylabel(OBS_LABELS[obs])
        ax.legend(fontsize=8)
    fig.suptitle(f"N = {res['N']},  K = {res['K']:g},  {res['n_rep']} replicas")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=200)
    return fig



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################




def plot_equi_table(table, save=None):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for N in sorted({r["N"] for r in table}):
        rec = sorted((r for r in table if r["N"] == N), key=lambda r: r["K"])
        K = [r["K"] for r in rec]
        b = [np.nan if r["burn_in"] is None else r["burn_in"] for r in rec]
        ax.plot(K, b, "o-", ms=4, label=f"N = {N}")
    ax.set_yscale("log")
    ax.set_xlabel(r"$K = \beta\epsilon$")
    ax.set_ylabel(r"$\tau_{eq}$ (step)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=200)
    return fig
