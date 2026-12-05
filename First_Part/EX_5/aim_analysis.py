from numbers import Number

import numpy as np

from aim_core import load_final_profile

def fit_velocity(t, x):
    """drift of x(t) with linear fit. 
    Ouput: (v, intercept)"""
    v, c = np.polyfit(t, x, 1)
    return v, c


def msd_analysis(t, ux, uy):
    """MSD of an ensable of trajectory (shape (n_real, n_t)).
    Output: dict with keys
      msd_x  = <dx^2>,  msd_y = <dy^2>,   var_x = <dx^2> - <dx>^2,   mean_x = <dx>
    """
    mean_x = ux.mean(axis=0)
    return dict(
        mean_x=mean_x,
        msd_x=(ux ** 2).mean(axis=0),
        msd_y=(uy ** 2).mean(axis=0),
        var_x=ux.var(axis=0),
    )


def msd_theory(t, D, eps):
    """MSD and var theoretical:
       <dx>   = 2 D eps s t
       Var x  = 2 D t              
       <dx^2> = 2 D t + (2 D eps t)^2
       <dy^2> = 2 D t
    """
    v = 2.0 * D * eps
    return dict(mean_x=v * t, var_x=2 * D * t, msd_x=2 * D * t + (v * t) ** 2, msd_y=2 * D * t)


def check_velocity(t, ux, D, eps, s=+1):
    """Confront between measured velocity (fit of the ensamble mean with error from the same ensamble)
    against v_x = 2*D*eps*s."""
    v_th = 2.0 * D * eps * s
    if ux.shape[0] > 1:
        slopes = np.array([np.polyfit(t, u, 1)[0] for u in ux])
        v, dv = slopes.mean(), slopes.std(ddof=1) / np.sqrt(len(slopes))
    else:
        v, dv = fit_velocity(t, ux[0])[0], np.nan
    return dict(v_meas=v, v_err=dv, v_theory=v_th)


###############################################################################################################################
###############################################################################################################################
###############################################################################################################################


def max_fluctuation(m_x):
    """maximum fluctuation of m(x)."""
    m_x = np.asarray(m_x)
    return float(np.max(np.abs(m_x)))


def max_fluctuation_runs(outdir, Lx, Ly, D, eps, T_list, rho0_list):
    """tab of the max fluctuations of m(x) for all combinations of (T, rho0) with fixed eps.
    Output: array of shape (len(T_list), len(rho0_list)) (NaN if missing file)."""
    T_list, rho0_list = np.atleast_1d(T_list), np.atleast_1d(rho0_list)
    out = np.full((len(T_list), len(rho0_list)), np.nan)
    for i, T in enumerate(T_list):
        for j, r in enumerate(rho0_list):
            try:
                _, m = load_final_profile(outdir, Lx, Ly, D, eps, T, r)
                out[i, j] = max_fluctuation(m)
            except FileNotFoundError:
                pass
    return out


###############################################################################################################################
###############################################################################################################################
###############################################################################################################################


def liquid_fraction(m_x, threshold):
    """fraction of x with |m(x)| > threshold."""
    m_x = np.asarray(m_x)
    mask = (np.abs(m_x) > threshold)
    return float(mask.mean())


def get_threshold(threshold, eps=None, T=None):
    """threshold could be a number or a dict with (eps, T), T or eps."""
    if isinstance(threshold, Number):
        return float(threshold)
    for key in ((eps, T), T, eps):
        if key in threshold:
            return float(threshold[key])
    raise KeyError(f"threshold not found for eps={eps}, T={T}")


def liquid_fraction_vs_rho0(outdir, Lx, Ly, D, eps, T, rho0_list, threshold):
    """% of liquid phase for rho0.
    Output: (rho0 ordinati, frac) (missing run ignored)."""
    thr = get_threshold(threshold, eps, T)
    rr, ff = [], []
    for r in np.sort(np.atleast_1d(rho0_list)):
        try:
            _, m = load_final_profile(outdir, Lx, Ly, D, eps, T, r)
        except FileNotFoundError:
            continue
        rr.append(r)
        ff.append(liquid_fraction(m, thr))
    return np.array(rr), np.array(ff)


def find_transition_points(rho0, frac, tol=0.0):
    """finds last 0% and first 100% liquid fracions.
    Output:
       rho_gas_end   : last rho0 with frac <= tol            [NaN if it doesn't exists]
       rho_liquid_start : first rho0 with frac >= 1 - tol    [NaN if it doesn't exists]
    """
    rho0, frac = np.asarray(rho0), np.asarray(frac)
    zero = np.where(frac <= tol)[0]
    one = np.where(frac >= 1.0 - tol)[0]
    rho_gas_end = rho0[zero[-1]] if len(zero) else np.nan
    rho_liq_start = rho0[one[0]] if len(one) else np.nan
    return float(rho_gas_end), float(rho_liq_start)


###############################################################################################################################
###############################################################################################################################
###############################################################################################################################


def phase_diagram_data(outdir, Lx, Ly, D, eps, T_list, rho0_list, threshold, tol=0.0):
    """for every T: rho_gas_end and rho_liquid_start (with fixed eps).
    Output: dict with T, rho_gas, rho_liq (alligned arrays)."""
    T_list = np.atleast_1d(T_list)
    rho_gas = np.full(len(T_list), np.nan)
    rho_liq = np.full(len(T_list), np.nan)
    for i, T in enumerate(T_list):
        r, f = liquid_fraction_vs_rho0(outdir, Lx, Ly, D, eps, T, rho0_list, threshold)
        if len(r):
            rho_gas[i], rho_liq[i] = find_transition_points(r, f, tol)
    return dict(T=T_list, rho_gas=rho_gas, rho_liq=rho_liq)
