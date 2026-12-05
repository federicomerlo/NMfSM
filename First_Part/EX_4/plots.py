import os

import matplotlib.pyplot as plt
import numpy as np

import analysis as an
from main_run import list_runs, load_run
from ex_5_analysis_fun_part_1 import autocorrelation

from matplotlib.ticker import MaxNLocator, ScalarFormatter

OBS = an.OBS
LABELS = {"m": r"$m$", "m2": r"$m^2$",
          "rg_par2": r"$R^2_{g,\parallel}$", "rg_perp2": r"$R^2_{g,\perp}$"}


def _save(fig, save_dir, name):
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, name), dpi=200, bbox_inches="tight")


def pick_Ks(folder, N, Ks=None):
    avail = sorted(k for n, k, _ in list_runs(folder) if n == N)
    if Ks is not None:
        return [min(avail, key=lambda a: abs(a - k)) for k in Ks]
    if len(avail) <= 3:
        return avail
    return [avail[0], avail[len(avail) // 2], avail[-1]]


def largest_N(folder):
    return max(n for n, _, _ in list_runs(folder))


def _load(folder, N, K):
    for n, k, p in list_runs(folder):
        if n == N and abs(k - K) < 1e-9:
            return load_run(p)
    raise FileNotFoundError((N, K))



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################



def plot_evolutions(folder, N=None, Ks=None, obs=OBS, t_range=None,
                    max_points=5000, save_dir=None):
    """plots a figure for the evolution of every observable"""
    N = N or largest_N(folder)
    Ks = pick_Ks(folder, N, Ks)
    runs = [_load(folder, N, K) for K in Ks]
    figs = {}
    for o in obs:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        for r, K in zip(runs, Ks):
            x = r[o]
            t = np.arange(len(x))
            if t_range:
                t, x = t[t_range[0]:t_range[1]], x[t_range[0]:t_range[1]]
            idx = np.linspace(0, len(x) - 1, min(max_points, len(x))).astype(int)
            ax.plot(t[idx], x[idx], lw=0.8, label=f"K = {K:g}")
        ax.set_xlabel("step (after eqilibration)")
        ax.set_ylabel(LABELS[o])
        ax.set_title(f"N = {N}")
        ax.legend()
        fig.tight_layout()
        _save(fig, save_dir, f"evolution_{o}_N{N}.png")
        figs[o] = fig
    return figs


##########################################################################################################################
##########################################################################################################################
##########################################################################################################################


def plot_final_configs(folder, N=None, Ks=None, save_dir=None):
    """Plots the requested final configuration of the positive SAW."""
    N = N or largest_N(folder)
    Ks = pick_Ks(folder, N, Ks)
    fig, axes = plt.subplots(1, len(Ks), figsize=(4.8 * len(Ks), 4.2), squeeze=False)
    for ax, K in zip(axes[0], Ks):
        w = _load(folder, N, K)["walk_final"]
        ax.plot(w[:, 0], w[:, 1], "-", color="0.35", lw=1.2, zorder=1)
        cont = w[:, 1] == 0
        ax.scatter(w[~cont, 0], w[~cont, 1], s=14, color="C0", zorder=2)
        ax.scatter(w[cont, 0], w[cont, 1], s=22, color="C3", zorder=3)
        ax.scatter(*w[0], s=70, marker="s", color="k", zorder=4)
        ax.axhline(-0.5, color="k", lw=2)
        ax.set_aspect("equal")
        ax.set_title(f"N = {N},  K = {K:g},  m = {int(cont[1:].sum())}")
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    _save(fig, save_dir, f"final_configs_N{N}.png")
    return fig


##########################################################################################################################
##########################################################################################################################
##########################################################################################################################


def plot_m_dist(folder, N=None, Ks=None, bins=30, alpha=0.5, size=(8,5),
                   density=False, save_dir=None):
    """Histograms of P(m)."""
    N = N or largest_N(folder)
    Ks = pick_Ks(folder, N, Ks)
    runs = [_load(folder, N, K) for K in Ks]
    fig, ax = plt.subplots(figsize=size)
    for r, K in zip(runs, Ks):
        m = r["m"]
        ax.hist(m, bins=bins, alpha=alpha,
                density=density, label=f"K = {K:g}")
    ax.set_xlabel("m")
    ax.set_ylabel("Density" if density else "Frequency")
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_scientific(True)
    fmt.set_powerlimits((0, 0))                       
    ax.yaxis.set_major_formatter(fmt)
    ax.set_title(f"N = {N}")
    ax.legend()
    ax.grid()
    fig.tight_layout()
    _save(fig, save_dir, f"histogram_m_N{N}.png")
    return fig



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################



def plot_autocorr_examples(folder, N=None, Ks=None, obs=OBS, delay_max=None, save_dir=None, size=(10, 3.8)):
    """Plots autocorrelation function vs delay and delta vs block length"""
    N = N or largest_N(folder)
    Ks = pick_Ks(folder, N, Ks)
    runs = [_load(folder, N, K) for K in Ks]
    figs = {}
    for o in obs:
        fig, (ar, ab) = plt.subplots(1, 2, figsize=size)
        data = []
        for r, K, c in zip(runs, Ks, plt.rcParams["axes.prop_cycle"].by_key()["color"]):
            x = r[o].astype(float)
            try:
                rho = autocorrelation(x)
            except ValueError:
                continue
            ts, tau = an.tau_last_1e(rho)
            l, s = an.block_curve(x, an.mean_stat)
            fit = an.plateau_fit(l, s)
            data.append((K, c, rho, ts, tau, l, s, fit))
        dm = delay_max or int(6 * max([d[4] for d in data if np.isfinite(d[4])] + [10]))
        for K, c, rho, ts, tau, l, s, fit in data:
            t = np.arange(len(rho))
            ar.plot(t[:dm], rho[:dm], color=c, lw=1.2, label=f"K = {K:g}  ($\\tau$ = {tau:.3g})")
            if np.isfinite(ts):
                ar.plot([ts], [np.exp(-1)], "o", color=c, ms=5)
            ab.plot(l, s, "o", color=c, ms=3.5, label=f"K = {K:g}")
            if np.isfinite(fit["tau_fit"]):
                ll = np.geomspace(l[0], l[-1], 200)
                ab.plot(ll, an._saturation(ll, fit["plateau"], fit["tau_fit"]), "-", color=c, lw=1)
                ab.axhline(fit["plateau"], color=c, ls=":", lw=0.9)
        ar.axhline(np.exp(-1), color="k", ls="--", lw=1, label="1/e")
        ar.axhline(0, color="k", lw=0.6)
        ar.set_xlim(0, dm)
        ar.set_xlabel("delay")
        ar.set_ylabel(r"$\rho(t)$")
        ar.set_title(f"Autocorrelation, {LABELS[o]}, N = {N}", fontsize=10)
        ar.legend(fontsize=8)
        ar.grid(alpha=0.3)

        ab.set_xlabel("block length l")
        ab.set_ylabel(r"$\delta(l)$")
        ab.set_title(f"Block analysis, {LABELS[o]}, N = {N}", fontsize=10)
        ab.legend(fontsize=8)
        ab.grid(alpha=0.3, which="both")

        for a in (ar, ab):
            a.xaxis.set_major_locator(MaxNLocator(nbins=4))
            fmt = ScalarFormatter(useMathText=True)
            #fmt.set_scientific(True)
            #fmt.set_powerlimits((0, 0))                       
            a.xaxis.set_major_formatter(fmt)
            a.tick_params(axis="x", labelsize=8)

        fig.tight_layout()
        _save(fig, save_dir, f"autocorr_block_{o}_N{N}.png")
        figs[o] = fig
    return figs



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################



def plot_vs_K(df, obs=("m", "rg_par2", "rg_perp2"), N_list=None, normalize_m=False,
              logy=False, save_dir=None, color=None):
    """
    Plots <O>(K) with error from block analysis.
    normalize_m=True: for m plots <m>/N.
    """
    N_list = N_list or sorted(df.N.unique())
    figs = {}
    for o in obs:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for i, N in enumerate(N_list):
            if color is not None:
                g = df[df.N == N].sort_values("K")
                f = 1.0 / N if (o == "m" and normalize_m) else 1.0
                ax.errorbar(g.K, g[f"{o}_mean"] * f, yerr=g[f"{o}_err"] * f,
                            fmt="o-", ms=3.5, lw=0.9, capsize=2, label=f"N = {N}", color=color[i])
                
            if color is None:
                g = df[df.N == N].sort_values("K")
                f = 1.0 / N if (o == "m" and normalize_m) else 1.0
                ax.errorbar(g.K, g[f"{o}_mean"] * f, yerr=g[f"{o}_err"] * f,
                            fmt="o-", ms=3.5, lw=0.9, capsize=2, label=f"N = {N}")
        ax.set_xlabel(r"$K = \beta\epsilon$")
        lab = LABELS[o] + (r"$/N$" if (o == "m" and normalize_m) else "")
        ax.set_ylabel(r"$\langle$" + lab + r"$\rangle$")
        if logy:
            ax.set_yscale("log")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        _save(fig, save_dir, f"mean_{o}_vs_K.png")
        figs[o] = fig
    return figs



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################



def plot_chi(df, Kc_table=None, N_list=None, save_dir=None, color=None):
    """plots chi(K) vs N; if Kc_table (an.estimate_Kc) is given, signals the maximum."""
    N_list = N_list or sorted(df.N.unique())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, N in enumerate(N_list):
        g = df[df.N == N].sort_values("K")
        if color is not None:

            line = ax.errorbar(g.K, g.chi, yerr=g.chi_err, fmt="o-", ms=3.5, lw=0.9,
                               capsize=2, label=f"N = {N}", color=color[i])
            if Kc_table is not None:
                row = Kc_table[Kc_table.N == N]
                if len(row):
                    k = row.iloc[0].K_parab
                    k = row.iloc[0].K_argmax if not np.isfinite(k) else k
                    ax.axvline(k, color=color[i], ls="--", lw=0.8)

        if color is None:
        
            line = ax.errorbar(g.K, g.chi, yerr=g.chi_err, fmt="o-", ms=3.5, lw=0.9,
                               capsize=2, label=f"N = {N}", color=f"C{i % 10}")
            if Kc_table is not None:
                row = Kc_table[Kc_table.N == N]
                if len(row):
                    k = row.iloc[0].K_parab
                    k = row.iloc[0].K_argmax if not np.isfinite(k) else k
                    ax.axvline(k, color=f"C{i % 10}", ls="--", lw=0.8)
    ax.set_xlabel(r"$K = \beta\epsilon$")
    ax.set_ylabel(r"$\chi = (\langle m^2\rangle - \langle m\rangle^2)/N$")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, save_dir, "chi_vs_K.png")
    return fig



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################




def plot_chi_block(folder, N, K, save_dir=None, size=(6.5, 4)):
    """Plots sigma_chi(l) with fit of plateau."""
    r = _load(folder, N, K)
    m = r["m"].astype(float)
    l, s = an.block_curve(m, an.make_chi_stat(N))
    fit = an.plateau_fit(l, s)
    fig, ax = plt.subplots(figsize=size)
    ax.plot(l, s, "o", ms=4)
    if np.isfinite(fit["tau_fit"]):
        ll = np.geomspace(l[0], l[-1], 200)
        ax.plot(ll, an._saturation(ll, fit["plateau"], fit["tau_fit"]), "-")
    ax.axhline(fit["plateau"], color="k", ls=":",
               label=f"plateau = {fit['plateau']:.3g}" + ("" if fit["ok"] else "  (plateau not reached!)"))
    #ax.set_xscale("log")
    ax.set_xlabel("block length l")
    ax.set_ylabel(r"$\delta(l)$")
    ax.set_title(f"N = {N}, K = {K:g}")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    fmt = ScalarFormatter(useMathText=True)
    #fmt.set_scientific(True)
    #fmt.set_powerlimits((0, 0))                       
    ax.xaxis.set_major_formatter(fmt)
    ax.tick_params(axis="x", labelsize=10)
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    _save(fig, save_dir, f"chi_block_N{N}_K{K:g}.png")
    return fig
