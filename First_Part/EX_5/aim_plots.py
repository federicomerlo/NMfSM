from itertools import product
from math import ceil

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from aim_core import (single_particle_ensemble, load_run, load_final_profile)
from aim_analysis import (fit_velocity, msd_analysis, msd_theory, check_velocity,
                          max_fluctuation, liquid_fraction_vs_rho0,
                          find_transition_points, get_threshold, phase_diagram_data)


###############################################################################################################################
###############################################################################################################################
###############################################################################################################################


def _make_axes(n, ncols=2, size=(6.0, 4.2)):
    """grid for plots with max 2 figures per row"""
    ncols = max(1, min(ncols, n))
    nrows = ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(size[0] * ncols, size[1] * nrows),
                             squeeze=False)
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def _combos(*lists):
    return list(product(*[np.atleast_1d(l) for l in lists]))


###############################################################################################################################
###############################################################################################################################
###############################################################################################################################


def plot_single_particle_position(eps_list, t_max=200.0, dt_rec=0.25, D=1.0, s=+1,
                                  Lx=10, Ly=10, seed=1, ncols=2, size=(6.0, 4.2)):
    """x(t) of a single particle (no spin flip) + measured and theoric drift.
    Output: dict {eps: (v_meas, v_theory)}."""
    eps_list = np.atleast_1d(eps_list)
    fig, axes = _make_axes(len(eps_list), ncols, size)
    res = {}
    for ax, eps in zip(axes, eps_list):
        t, ux, uy = single_particle_ensemble(t_max, dt_rec, eps, D, s, 1, Lx, Ly, seed)
        v, c = fit_velocity(t, ux[0])
        v_th = 2 * D * eps * s
        ax.plot(t, ux[0], lw=1, label="simulation")
        ax.plot(t, v * t + c, "k--", lw=1.2, label=f"fit: v = {v:.3f}")
        ax.plot(t, v_th * t, "r:", lw=1.5, label=f"theoric 2Dεs = {v_th:.3f}")
        ax.set(xlabel="t", ylabel="unwrapped x(t)", title=f"ε = {eps:g},  s = {s:+d},  D = {D:g}")
        ax.legend()
        ax.grid(alpha=0.3)
        res[float(eps)] = (v, v_th)
    fig.tight_layout()
    return fig, res


def plot_msd(eps_list, t_max=100.0, dt_rec=0.5, D=1.0, s=+1, n_real=300,
             Lx=10, Ly=10, seed=1, ncols=2, size=(6.0, 4.2)):
    """longitudinal and transversal MSD (mean over n_real indipendent realizations).
    Output: dict {eps: dict(v_meas, v_err, v_theory)}."""
    eps_list = np.atleast_1d(eps_list)
    fig, axes = _make_axes(len(eps_list), ncols, size)
    res = {}
    for ax, eps in zip(axes, eps_list):
        t, ux, uy = single_particle_ensemble(t_max, dt_rec, eps, D, s, n_real, Lx, Ly, seed)
        ux = ux * np.sign(s)                    
        msd = msd_analysis(t, ux, uy)
        th = msd_theory(t, D, eps)
        tt = t[1:]
        ax.plot(tt, msd["msd_x"][1:], "o", ms=3, color="C0", label=r"$\langle\Delta x^2\rangle$")
        ax.plot(tt, th["msd_x"][1:], "-", color="C0", label=r"theory $2Dt+(2D\epsilon t)^2$")
        #ax.plot(tt, msd["var_x"][1:], "s", ms=3, color="C2", label=r"Var$(x)$")
        #ax.plot(tt, th["var_x"][1:], "-", linewidth=2, color="C2", label=r"theory $2Dt$")
        ax.plot(tt, msd["msd_y"][1:], "^", ms=3, color="C1", label=r"$\langle\Delta y^2\rangle$")
        ax.plot(tt, th["msd_y"][1:], "-", color="C1", label=r"theory $2Dt$")
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set(xlabel="t", ylabel="MSD", title=f"ε = {eps:g},  D = {D:g},  {n_real} realizations")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")
        res[float(eps)] = check_velocity(t, ux, D, eps, +1)
    fig.tight_layout()
    print("v_x = 2*D*eps*s:")
    for e, r in res.items():
        print(f"  eps={e:g}:  v mesured = {r['v_meas']:.4f} ± {r['v_err']:.4f}   theory = {r['v_theory']:.4f}")
    return fig, res


###############################################################################################################################
###############################################################################################################################
###############################################################################################################################


def plot_profiles(outdir, Lx, Ly, D, eps_list, T_list, rho0_list, ncols=2, size=(6.0, 4.2)):
    """plot of rho(x) e m(x) of the final step."""
    combos = _combos(eps_list, T_list, rho0_list)
    fig, axes = _make_axes(len(combos), ncols, size)
    x = np.arange(Lx)
    for ax, (eps, T, r) in zip(axes, combos):
        try:
            rho_x, m_x = load_final_profile(outdir, Lx, Ly, D, eps, T, r)
        except FileNotFoundError:
            ax.text(0.5, 0.5, "run not found", ha="center", transform=ax.transAxes)
            ax.set_title(f"ε={eps:g}, T={T:g}, ρ0={r:g}")
            continue
        ax.plot(x, rho_x, color="C0", label=r"$\rho(x)$")
        ax.plot(x, m_x, color="C3", label=r"$m(x)$")
        ax.axhline(0, color="gray", lw=0.6)
        ax.set(xlabel="x", ylabel=r"$\rho,\ m$", title=f"ε={eps:g},  T={T:g},  ρ0={r:g}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        print(f"eps={eps:g} T={T:g} rho0={r:g}:  max|m(x)| = {max_fluctuation(m_x):.4f}")
    fig.tight_layout()
    return fig


def plot_spacetime(outdir, Lx, Ly, D, eps_list, T_list, rho0_list, variable="rho",
                   cmap=None, ncols=2, size=(6.0, 4.2), fontsize=10):
    """space-time plot:  color describes rho(x,t) (or m(x,t) if variable='m').
    Runs must have been saved with mode='evolution'."""
    combos = _combos(eps_list, T_list, rho0_list)
    fig, axes = _make_axes(len(combos), ncols, size)
    for ax, (eps, T, r) in zip(axes, combos):
        try:
            d = load_run(outdir, "evolution", Lx, Ly, D, eps, T, r)
        except FileNotFoundError:
            ax.text(0.5, 0.5, "run 'evolution' not found", ha="center", transform=ax.transAxes)
            ax.set_title(f"ε={eps:g}, T={T:g}, ρ0={r:g}")
            continue
        t = d["t"]
        if variable == "rho":
            Z, cm, label, norm = d["rho_xt"], cmap or "viridis", r"$\rho(x,t)$", None
        else:
            Z, label = d["m_xt"], r"$m(x,t)$"
            lim = max(1e-9, float(np.abs(Z).max()))
            cm, norm = cmap or "RdBu_r", TwoSlopeNorm(0, -lim, lim)
        im = ax.imshow(Z, origin="lower", aspect="auto", cmap=cm, norm=norm,
                       extent=[0, Lx, t[0], t[-1]], interpolation="nearest")
        cbar=fig.colorbar(im, ax=ax)
        # Dimensione della label della colorbar
        cbar.set_label(label, fontsize=fontsize)
        # Dimensione dei valori numerici della colorbar
        cbar.ax.tick_params(axis="y", labelsize=fontsize)
        ax.set(xlabel="x", ylabel="t", title=f"ε={eps:g},  T={T:g},  ρ0={r:g}")
        ax.xaxis.label.set_size(fontsize)
        ax.yaxis.label.set_size(fontsize)
        ax.title.set_size(fontsize)
        ax.tick_params(axis="both", labelsize=fontsize)
    fig.tight_layout()
    return fig


###############################################################################################################################
###############################################################################################################################
###############################################################################################################################


def plot_liquid_fraction(outdir, Lx, Ly, D, eps_list, T_list, rho0_list, threshold,
                        tol=0.0, ncols=2, size=(6.0, 4.2)):
    """% of x-points occupied by liquid phase vs rho0 (the % is calculated by 'liquid_fraction_vs_rho0'),
    signals last rho0 at 0% and first rho0 at 100%.
    threshold: number or dict with (eps,T) / T / eps (min m to pass to signal an x as in liquid-phase).
    Ouput: dict {(eps,T): (rho_gas_end, rho_liquid_start)}."""
    combos = _combos(eps_list, T_list)
    fig, axes = _make_axes(len(combos), ncols, size)
    res = {}
    for ax, (eps, T) in zip(axes, combos):
        r, f = liquid_fraction_vs_rho0(outdir, Lx, Ly, D, eps, T, rho0_list, threshold)
        thr = get_threshold(threshold, eps, T)
        if len(r) == 0:
            ax.text(0.5, 0.5, "no run found", ha="center", transform=ax.transAxes)
            ax.set_title(f"ε={eps:g}, T={T:g}")
            continue
        ax.plot(r, 100 * f, "o-", color="C0")
        g, l = find_transition_points(r, f, tol)
        if np.isfinite(g):
            ax.axvline(g, color="C2", ls="--", label=f"last 0%:  ρ0 = {g:.3g}")
        if np.isfinite(l):
            ax.axvline(l, color="C3", ls="--", label=f"first 100%:  ρ0 = {l:.3g}")
        ax.set(xlabel=r"$\rho_0$", ylabel="% liquid phase",
               title=f"ε={eps:g},  T={T:g}  (threshold = {thr:.3g})", ylim=(-3, 103))
        if np.isfinite(g) or np.isfinite(l):
            ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        res[(float(eps), float(T))] = (g, l)
    fig.tight_layout()
    return fig, res


###############################################################################################################################
###############################################################################################################################
###############################################################################################################################



def plot_phase_diagram(outdir, Lx, Ly, D, eps_list, T_list, rho0_list, threshold,
                    tol=0.0, ncols=2, size=(6.0, 4.2)):
    """phase diagram for rho0 and T.
    'last 0%' = gas phase end; 'first 100%' = liquid phase start; in between coexistence.
    threshold: number, dict {T: threshold} / {(eps,T): threshold}, or list aligned with T_list.
    Ouput: dict {eps: dati}."""
    eps_list = np.atleast_1d(eps_list)
    T_list = np.sort(np.atleast_1d(T_list))
    if isinstance(threshold, (list, tuple, np.ndarray)):
        threshold = {float(T): float(th) for T, th in zip(np.atleast_1d(T_list), threshold)}
    fig, axes = _make_axes(len(eps_list), ncols, size)
    out = {}
    rmax = float(np.max(rho0_list))
    rmin = float(np.min(rho0_list))
    for ax, eps in zip(axes, eps_list):
        d = phase_diagram_data(outdir, Lx, Ly, D, eps, T_list, rho0_list, threshold, tol)
        out[float(eps)] = d
        T, g, l = d["T"], d["rho_gas"], d["rho_liq"]
        g_f = np.where(np.isfinite(g), g, rmin)
        l_f = np.where(np.isfinite(l), l, rmax)
        ax.fill_betweenx(T, rmin, g_f, color="C9", alpha=0.35, label="gas")
        ax.fill_betweenx(T, g_f, l_f, color="C1", alpha=0.35, label="mixed phase")
        ax.fill_betweenx(T, l_f, rmax, color="C3", alpha=0.35, label="liquid")
        ax.plot(g, T, "o-", color="C0", label="last 0%")
        ax.plot(l, T, "s-", color="C3", label="first 100%")
        ax.set(xlabel=r"$\rho_0$", ylabel="T", xlim=(rmin, rmax), title=f"ε = {eps:g}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig, out
