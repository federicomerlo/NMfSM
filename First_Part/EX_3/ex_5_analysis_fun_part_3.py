
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


import ex_5_analysis_fun_part_1

autocorrelation = ex_5_analysis_fun_part_1.autocorrelation
tau_from_1e = ex_5_analysis_fun_part_1.tau_from_1e
block_delta = ex_5_analysis_fun_part_1.block_delta







def ensemble_autocorrelation_analysis(
    results,
    tau_eq,
    observable="R_ee",
    alpha=0.2,
    my_colors=None,
    m_max=None,
    title=None
):
    """
    Analyze autocorrelation functions and block analysis of an ensemble
    of independent simulations for different values of N.

    Parms:
    results : dict
        Dictionary containing simulation results.
    tau_eq : array-like
        Equilibration times, one for each N in sorted(results.keys()).
    observable : str, default="R_ee"
        Observable to analyze. Only "R_ee" and "R_g" are accepted.
    alpha : float, default=0.2
        Transparency of individual delta(m) curves.
    my_colors : list, default=None
        List of colors, one for each N.
    m_max : array-like or None, default=None
        Maximum block size for each N.
    title : str or None, default=None
        Custom title for the plots. If None, observable is used.

    Output:
    analysis : dict
        Dictionary containing the analysis results for each N.
    plot of autocorrelation vs delay and delta vs block length
    """
    analysis = {}
    N_values = sorted(results.keys())
    tau_eq = np.asarray(tau_eq, dtype=int)
    if len(tau_eq) != len(N_values):
        raise ValueError(
            "tau_eq must contain one element for each value of N."
        )
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1.")
    if observable not in ["R_ee", "R_g"]:
        raise ValueError(
            "observable must be either 'R_ee' or 'R_g'."
        )
    if m_max is not None:
        m_max = np.asarray(m_max)
        if m_max.ndim != 1 or len(m_max) != len(N_values):
            raise ValueError(
                "m_max must contain one value for each value of N."
            )
        if not np.all(np.isfinite(m_max)) or np.any(m_max < 1):
            raise ValueError(
                "All m_max values must be finite and at least 1."
            )
        m_max = m_max.astype(int)
    if my_colors is None:
        my_colors = plt.cm.viridis(
            np.linspace(0, 1, len(N_values))
        )
    if len(my_colors) != len(N_values):
        raise ValueError(
            "my_colors must contain one color for each value of N."
        )
    plot_title = observable if title is None else title
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for j, (N, color) in enumerate(zip(N_values, my_colors)):
        tau = tau_eq[j]
        data = np.asarray(results[N][observable], dtype=float)
        if data.ndim != 2:
            raise ValueError(
                f"Invalid data dimensions for N={N}."
            )
        if tau < 0 or tau >= data.shape[1]:
            raise ValueError(f"Invalid tau_eq for N={N}.")
        if m_max is None:
            m_max_N = max(1, (data.shape[1] - tau) // 10)
        else:
            m_max_N = m_max[j]
        rho_runs = []
        tau_runs = []
        block_runs = []
        for i in range(data.shape[0]):
            x = data[i, tau:]
            if len(x) < 4:
                raise ValueError(
                    f"Time series too short for N={N}, run={i}, "
                    f"observable={observable}."
                )
            rho_x = autocorrelation(x)
            rho_runs.append(rho_x)
            t_star, tau_x = tau_from_1e(rho_x)
            tau_runs.append(tau_x)
            m_x, k_x, delta_x = block_delta(x, m_max_N)
            block_runs.append((m_x, delta_x))
        min_len = min(len(rho) for rho in rho_runs)
        rho_mean = np.mean(
            [rho[:min_len] for rho in rho_runs],
            axis=0
        )
        t = np.arange(min_len)
        tau_runs = np.asarray(tau_runs)
        tau_1e_mean = np.mean(tau_runs)
        tau_1e_std = (
            np.std(tau_runs, ddof=1)
            if len(tau_runs) > 1
            else 0.0
        )
        m_common = block_runs[0][0].copy()
        for m, delta in block_runs[1:]:
            m_common = np.intersect1d(m_common, m)
        if len(m_common) == 0:
            raise ValueError(
                f"No common block sizes between runs for N={N}."
            )
        delta_matrix = []
        for m, delta in block_runs:
            indices = np.searchsorted(m, m_common)
            delta_matrix.append(delta[indices])
        delta_mean = np.mean(delta_matrix, axis=0)
        ax[0].plot(
            t,
            rho_mean,
            color=color,
            label=f"N = {N}"
        )
        for m, delta in block_runs:
            ax[1].plot(
                m,
                delta,
                color=color,
                alpha=alpha,
                linewidth=1
            )
        ax[1].plot(
            m_common,
            delta_mean,
            color=color,
            linewidth=2,
            label=f"N = {N}"
        )
        analysis[N] = {
            "rho": rho_mean,
            "t": t,
            "tau_1e_runs": tau_runs,
            "tau_1e_mean": tau_1e_mean,
            "tau_1e_std": tau_1e_std,
            "m_max": m_max_N,
            "m_x": m_common,
            "delta_x": delta_mean,
            "delta_x_runs": block_runs
        }
        print(
            f"N = {N:4d} | "
            f"tau_eq = {tau:6d} | "
            f"m_max = {m_max_N:6d} | "
            f"tau_1/e mean = "
            f"{tau_1e_mean:.2f} ± {tau_1e_std:.2f}"
        )
    ax[0].axhline(
        np.exp(-1),
        color="black",
        linestyle="--",
        lw=1.2,
        label=r"$1/e$"
    )
    ax[0].set_xlabel("Delay t")
    ax[0].set_ylabel(r"$\rho(t)$")
    ax[0].set_title(f"Autocorrelation of {plot_title}")
    ax[0].grid(alpha=0.3)
    ax[0].legend(title="N")
    ax[1].set_xlabel("Block size m")
    ax[1].set_ylabel(r"$\delta(m)$")
    ax[1].set_title(f"Block Analysis of {plot_title}")
    ax[1].grid(alpha=0.3)
    ax[1].legend(title="N")
    plt.tight_layout()
    plt.show()
    return analysis



#########################################################################################################
#########################################################################################################
#########################################################################################################





def scaling_analysis(
    results,
    tau_eq,
    tau_1e_mean,
    tau_1e_std
):
    """
    Perform statistical and finite-size scaling analyses of R_ee and R_g.

    Parms:
    results : dict
        Dictionary indexed by N. Each entry must contain:
        - "R_ee": array of shape (L, T)
        - "R_g": array of shape (L, T)
        - "acceptance_all": list of L dictionaries containing
          acceptance rates for each move type.
    tau_eq : dict
        Nested dictionary:
        tau_eq["R_ee"][N] and tau_eq["R_g"][N].
    tau_1e_mean : dict
        Dictionary containing arrays of mean autocorrelation times:
        tau_1e_mean["R_ee"], tau_1e_mean["R_g"].
    tau_1e_std : dict
        Dictionary containing arrays of standard deviations:
        tau_1e_std["R_ee"], tau_1e_std["R_g"].

    Output
    summary : dict
        Statistical summary indexed by N and observable.
    acceptance_summary : dict
        Acceptance-rate summary indexed by N and move type.
    scaling : dict
        Finite-size scaling fit parameters for each observable.
    plots mean observable and second moment of the observables, taus and acceptance rate vs N
    """
    N_values = sorted(results.keys())
    N_array = np.asarray(N_values, dtype=float)
    observables = ["R_ee", "R_g"]
    for obs in observables:
        if obs not in tau_eq:
            raise KeyError(f"Missing {obs} in tau_eq.")
        if obs not in tau_1e_mean:
            raise KeyError(f"Missing {obs} in tau_1e_mean.")
        if obs not in tau_1e_std:
            raise KeyError(f"Missing {obs} in tau_1e_std.")
        if not all(N in tau_eq[obs] for N in N_values):
            raise ValueError(
                f"tau_eq['{obs}'] must contain a value for every N."
            )
        tau_1e_mean[obs] = np.asarray(
            tau_1e_mean[obs], dtype=float
        )
        tau_1e_std[obs] = np.asarray(
            tau_1e_std[obs], dtype=float
        )
        if len(tau_1e_mean[obs]) != len(N_values):
            raise ValueError(
                f"tau_1e_mean['{obs}'] must have length len(N_values)."
            )
        if len(tau_1e_std[obs]) != len(N_values):
            raise ValueError(
                f"tau_1e_std['{obs}'] must have length len(N_values)."
            )
        if np.any(tau_1e_std[obs] < 0):
            raise ValueError(
                f"tau_1e_std['{obs}'] cannot contain negative values."
            )
    summary = {}
    acceptance_summary = {}
    scaling = {}
    for N in N_values:
        summary[N] = {}
        for obs in observables:
            tau = int(tau_eq[obs][N])
            data = np.asarray(results[N][obs], dtype=float)
            if data.ndim != 2:
                raise ValueError(
                    f"{obs} must be a 2D array for N={N}."
                )
            if tau < 0 or tau >= data.shape[1]:
                raise ValueError(
                    f"Invalid tau_eq for {obs}, N={N}: {tau}."
                )
            run_means = []
            run_second_moments = []
            for i in range(data.shape[0]):
                x = data[i, tau:]
                if len(x) == 0:
                    raise ValueError(
                        f"Empty time series for N={N}, "
                        f"run={i}, obs={obs}."
                    )
                run_means.append(np.mean(x))
                run_second_moments.append(np.mean(x**2))
            run_means = np.asarray(run_means)
            run_second_moments = np.asarray(run_second_moments)
            summary[N][obs] = {
                "run_means": run_means,
                "mean": np.mean(run_means),
                "error": (
                    np.std(run_means, ddof=1)
                    if len(run_means) > 1 else 0.0
                ),
                "run_second_moments": run_second_moments,
                "second_moment": np.mean(run_second_moments),
                "second_moment_error": (
                    np.std(run_second_moments, ddof=1)
                    if len(run_second_moments) > 1 else 0.0
                )
            }
    for N in N_values:
        acceptance_summary[N] = {}
        acceptance_all = results[N].get("acceptance_all", [])
        all_move_names = sorted({
            move
            for run_acceptance in acceptance_all
            for move in run_acceptance
        })
        for move in all_move_names:
            run_values = np.asarray([
                run_acceptance[move]
                for run_acceptance in acceptance_all
                if move in run_acceptance
            ], dtype=float)
            acceptance_summary[N][move] = {
                "run_values": run_values,
                "mean": np.mean(run_values),
                "error": (
                    np.std(run_values, ddof=1)
                    if len(run_values) > 1 else 0.0
                )
            }
    def power_law(N, A, nu):
        return A * N**(2 * nu)
    fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))
    observable_labels = {
        "R_ee": r"$R_{ee}$",
        "R_g": r"$R_g$"
    }
    markers = {
        "R_ee": "o",
        "R_g": "s"
    }
    for obs in observables:
        means = np.array([
            summary[N][obs]["mean"]
            for N in N_values
        ])
        errors = np.array([
            summary[N][obs]["error"]
            for N in N_values
        ])
        second_moments = np.array([
            summary[N][obs]["second_moment"]
            for N in N_values
        ])
        second_errors = np.array([
            summary[N][obs]["second_moment_error"]
            for N in N_values
        ])
        axes1[0].errorbar(
            N_array,
            means,
            yerr=errors,
            marker=markers[obs],
            linestyle="-",
            capsize=3,
            label=observable_labels[obs]
        )
        axes1[1].errorbar(
            N_array,
            second_moments,
            yerr=second_errors,
            marker=markers[obs],
            linestyle="none",
            capsize=3,
            label=observable_labels[obs]
        )
        valid = (
            np.isfinite(second_moments)
            & np.isfinite(second_errors)
            & (second_moments > 0)
            & (second_errors >= 0)
        )
        N_fit = N_array[valid]
        y_fit = second_moments[valid]
        sigma_fit = second_errors[valid]
        if len(N_fit) < 2:
            print(
                f"Fit not possible for {obs}: too few valid points."
            )
            continue
        slope, intercept = np.polyfit(
            np.log(N_fit),
            np.log(y_fit),
            1
        )
        p0 = [np.exp(intercept), slope / 2]
        sigma_for_fit = (
            sigma_fit
            if np.all(sigma_fit > 0)
            else None
        )
        popt, pcov = curve_fit(
            power_law,
            N_fit,
            y_fit,
            p0=p0,
            sigma=sigma_for_fit,
            absolute_sigma=(sigma_for_fit is not None),
            maxfev=20000
        )
        A_fit, nu_fit = popt
        A_error = (
            np.sqrt(pcov[0, 0])
            if np.isfinite(pcov[0, 0]) and pcov[0, 0] >= 0
            else np.nan
        )
        nu_error = (
            np.sqrt(pcov[1, 1])
            if np.isfinite(pcov[1, 1]) and pcov[1, 1] >= 0
            else np.nan
        )
        N_line = np.logspace(
            np.log10(np.min(N_fit)),
            np.log10(np.max(N_fit)),
            200
        )
        axes1[1].plot(
            N_line,
            power_law(N_line, *popt),
            linestyle="--",
            label=(
                rf"{observable_labels[obs]} fit: "
                rf"$A N^{{2\nu}}$, $\nu={nu_fit:.3f}$"
            )
        )
        scaling[obs] = {
            "A": A_fit,
            "A_error": A_error,
            "nu": nu_fit,
            "nu_error": nu_error,
            "covariance": pcov
        }
        print(
            f"{obs}: A = {A_fit:.5g} +/- {A_error:.5g}, "
            f"nu = {nu_fit:.5f} +/- {nu_error:.5f}"
        )
    axes1[0].set_xscale("log")
    axes1[0].set_xlabel("N")
    axes1[0].set_ylabel("Mean observable")
    axes1[0].set_title("Mean observables")
    axes1[0].grid(alpha=0.3)
    axes1[0].legend()
    axes1[1].set_xscale("log")
    axes1[1].set_yscale("log")
    axes1[1].set_xlabel("N")
    axes1[1].set_ylabel(r"$\langle O^2\rangle$")
    axes1[1].set_title("Scaling of second moments")
    axes1[1].grid(alpha=0.3)
    axes1[1].legend()
    plt.tight_layout()
    plt.show()
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5))
    all_move_names = sorted({
        move
        for N in N_values
        for move in acceptance_summary[N]
    })
    for move in all_move_names:
        means = [
            acceptance_summary[N][move]["mean"]
            if move in acceptance_summary[N]
            else np.nan
            for N in N_values
        ]
        errors = [
            acceptance_summary[N][move]["error"]
            if move in acceptance_summary[N]
            else np.nan
            for N in N_values
        ]
        axes2[0].errorbar(
            N_array,
            means,
            yerr=errors,
            marker="o",
            capsize=3,
            linestyle="-",
            label=move
        )
    axes2[0].set_xscale("log")
    axes2[0].set_xlabel("N")
    axes2[0].set_ylabel("Acceptance rate")
    axes2[0].set_title("Acceptance rates")
    axes2[0].grid(alpha=0.3)
    axes2[0].legend(fontsize=8)
    for obs in observables:
        tau_eq_values = np.asarray(
            [tau_eq[obs][N] for N in N_values],
            dtype=float
        )
        axes2[1].plot(
            N_array,
            tau_eq_values,
            marker=markers[obs],
            linestyle="-",
            label=observable_labels[obs]
        )
    axes2[1].set_xscale("log")
    axes2[1].set_xlabel("N")
    axes2[1].set_ylabel(r"$\tau_{\mathrm{eq}}$")
    axes2[1].set_title("Equilibration times")
    axes2[1].grid(alpha=0.3)
    axes2[1].legend()
    for obs in observables:
        axes2[2].errorbar(
            N_array,
            tau_1e_mean[obs],
            yerr=tau_1e_std[obs],
            marker=markers[obs],
            capsize=3,
            linestyle="-",
            label=observable_labels[obs]
        )
    axes2[2].set_xscale("log")
    axes2[2].set_xlabel("N")
    axes2[2].set_ylabel(r"$\tau_{1/e}$")
    axes2[2].set_title(r"$\tau_{1/e}$ vs N")
    axes2[2].grid(alpha=0.3)
    axes2[2].legend()
    plt.tight_layout()
    plt.show()
    for N in N_values:
        print(f"\nN = {N}")
        for obs in observables:
            s = summary[N][obs]
            print(
                f"  {obs}: "
                f"<O> = {s['mean']:.6g} +/- {s['error']:.6g}, "
                f"<O^2> = {s['second_moment']:.6g} "
                f"+/- {s['second_moment_error']:.6g}"
            )
    return summary, acceptance_summary, scaling, fig1, fig2

