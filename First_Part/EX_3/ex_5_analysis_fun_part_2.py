
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

import ex_5_analysis_fun_part_1

autocorrelation = ex_5_analysis_fun_part_1.autocorrelation
tau_from_1e = ex_5_analysis_fun_part_1.tau_from_1e
block_delta = ex_5_analysis_fun_part_1.block_delta



def autocorrelation_family_analysis(
    mc_data,
    observable="",
    tau_eq=None,
    delay_max=None,
    m_max=None,
    colors=None,
    alpha=0.25,
    title=None
):
    """
    Analyse autocorrelation functions and block analysis
    for multiple Monte Carlo runs in each family.

    Parms:
    mc_data : dict
        Dictionary containing the Monte Carlo trajectories for each
        family. Each family must contain a 2D array under the key
        specified by `observable`, with shape (n_runs, n_steps).
    observable : str
        Observable to analyze. Must be either "R_ee" or "R_g".
    tau_eq : float, int, dict or None
        Equilibration time for each run.
    delay_max : float, int, dict or None
        Maximum autocorrelation delay to display for each run.
    m_max : float, int, dict or None
        Maximum block length used in block analysis.

    Output: dict where
        each top-level key corresponds to a family in `mc_data`.
        each family contains the following entries:
        - rho_matrix : ndarray, shape (n_runs, n_common_lags)
            Matrix containing the individual normalized autocorrelation
            functions of all runs in the family. Each row corresponds
            to one Monte Carlo run.
        - rho_mean : ndarray, shape (n_common_lags,)
            Mean normalized autocorrelation function calculated by
            averaging the individual autocorrelation functions over
            all runs in the family.
        - rho_lags : ndarray, shape (n_common_lags,)
            Integer time delays associated with the autocorrelation
            functions, starting at zero.
        - t_star : ndarray, shape (n_runs,)
            Characteristic autocorrelation times obtained from
            tau_from_1e for each individual run.
        - tau : ndarray, shape (n_runs,)
            Twice t_star.
        - mean_2t_1e : float
            Mean value of 2*t_1/e across all runs in the family.
        - delta_matrix : ndarray, shape (n_runs, n_common_blocks)
            Matrix containing the individual block fluctuation curves
            delta_j(m) for all runs in the family. Each row corresponds
            to one run.
        - delta_mean : ndarray, shape (n_common_blocks,)
            Mean block fluctuation curve obtained by averaging
            delta_j(m) over all runs in the family.
        - m : ndarray, shape (n_common_blocks,)
            Block lengths associated with the individual and mean
            block fluctuation curves.
        - k_matrix : ndarray, shape (n_runs, n_common_blocks)
            Matrix containing the individual number of blocks used
            in the block analysis for each run.
        - tau_eq : ndarray, shape (n_runs,)
            Equilibration time used for each run.
        - delay_max : ndarray, shape (n_runs,)
            Maximum autocorrelation delay specified for each run.
        - m_max : ndarray, shape (n_runs,)
            Maximum block length specified for each run.

    Plot of autocorrelation vs delay and delta vs block legth
    """
    if observable not in ("R_ee", "R_g"):
        raise ValueError(
            'observable must be either "R_ee" or "R_g".'
        )
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1.")
    if colors is None:
        colors = {
            "linear": "tab:red",
            "random": "tab:lime",
            "compact": "tab:blue"
        }
    if not mc_data:
        raise ValueError("mc_data cannot be empty.")
    def get_family_parameter(parameter, family, L, name):
        if parameter is None:
            return None
        if np.isscalar(parameter):
            values = np.full(L, float(parameter))
        elif isinstance(parameter, dict):
            if family not in parameter:
                raise ValueError(
                    f"Missing {name} for family {family}."
                )
            family_value = parameter[family]
            if np.isscalar(family_value):
                values = np.full(L, float(family_value))
            else:
                values = np.asarray(family_value, dtype=float)
                if values.ndim != 1 or len(values) != L:
                    raise ValueError(
                        f"{name} for {family} must be a scalar "
                        f"or an array with one value per run."
                    )
        else:
            raise ValueError(
                f"{name} must be a scalar or a dictionary."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain finite values.")
        return values
    results = {}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for family, data in mc_data.items():
        trajectories = np.asarray(data[observable], dtype=float)
        if trajectories.ndim != 2:
            raise ValueError(
                f"{family}: trajectories must be a 2D array."
            )
        L, n_steps = trajectories.shape
        if L == 0 or n_steps == 0:
            raise ValueError(
                f"{family}: trajectories cannot be empty."
            )
        tau_family = get_family_parameter(
            tau_eq, family, L, "tau_eq"
        )
        delay_family = get_family_parameter(
            delay_max, family, L, "delay_max"
        )
        m_family = get_family_parameter(
            m_max, family, L, "m_max"
        )
        if tau_family is None:
            tau_family = np.zeros(L)
        if np.any(tau_family < 0) or np.any(tau_family >= n_steps):
            raise ValueError(
                f"tau_eq for {family} must be >= 0 and < {n_steps}."
            )
        if delay_family is None:
            delay_family = np.full(L, n_steps - 1)
        if np.any(delay_family < 0):
            raise ValueError(
                f"delay_max for {family} must be non-negative."
            )
        if m_family is None:
            m_family = np.full(L, n_steps)
        if np.any(m_family < 1):
            raise ValueError(
                f"m_max for {family} must be >= 1."
            )
        rho_list = []
        tau_list = []
        t_star_list = []
        delta_list = []
        m_list = []
        k_list = []
        for j in range(L):
            start = int(np.ceil(tau_family[j]))
            x = trajectories[j, start:]
            if len(x) < 2:
                raise ValueError(
                    f"{family}, run {j}: insufficient data after tau_eq."
                )
            rho = autocorrelation(x)
            t_star, tau = tau_from_1e(rho)
            rho_list.append(rho)
            t_star_list.append(t_star)
            tau_list.append(tau)
            m_values, k_values, delta = block_delta(
                x, int(np.floor(m_family[j]))
            )
            m_list.append(np.asarray(m_values))
            k_list.append(np.asarray(k_values))
            delta_list.append(np.asarray(delta))
        min_rho_length = min(len(rho) for rho in rho_list)
        rho_matrix = np.array([
            rho[:min_rho_length] for rho in rho_list
        ])
        rho_mean = np.mean(rho_matrix, axis=0)
        rho_lags = np.arange(min_rho_length)
        min_delta_length = min(len(d) for d in delta_list)
        delta_matrix = np.array([
            d[:min_delta_length] for d in delta_list
        ])
        m_common = m_list[0][:min_delta_length]
        delta_mean = np.mean(delta_matrix, axis=0)
        k_matrix = np.array([
            k[:min_delta_length] for k in k_list
        ])
        tau_values = np.asarray(tau_list, dtype=float)
        mean_2t_1e = np.nanmean(tau_values)
        results[family] = {
            "rho_matrix": rho_matrix,
            "rho_mean": rho_mean,
            "rho_lags": rho_lags,
            "t_star": np.asarray(t_star_list),
            "tau": tau_values,
            "mean_2t_1e": mean_2t_1e,
            "delta_matrix": delta_matrix,
            "delta_mean": delta_mean,
            "m": m_common,
            "k_matrix": k_matrix,
            "tau_eq": tau_family,
            "delay_max": delay_family,
            "m_max": m_family
        }
        print(f"\nFamily: {family}")
        print(f"mean(2*t_1/e) = {mean_2t_1e:.6g}")
        print(f"std(2*t_1/e) = {np.std(tau_values):.6g}")
        color = colors.get(family, None)
        family_delay = int(np.floor(np.min(delay_family)))
        rho_mask = rho_lags <= family_delay
        axes[0].plot(
            rho_lags[rho_mask],
            rho_mean[rho_mask],
            color=color,
            linewidth=2,
            label=family
        )
        for j in range(L):
            axes[1].plot(
                m_list[j][:min_delta_length],
                delta_list[j][:min_delta_length],
                color=color,
                alpha=alpha,
                linewidth=1
            )
        axes[1].plot(
            m_common,
            delta_mean,
            "o-",
            color=color,
            markersize=4,
            linewidth=2,
            label=family
        )
    axes[0].axhline(
        np.exp(-1),
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=r"$1/e$"
    )
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].set_xlabel("delay $t$")
    axes[0].set_ylabel(r"$\overline{\rho}(t)$")
    axes[0].set_title(
        f'Normalized Autocorrelation Function for "{observable}"'
        if title is None
        else f'Normalized Autocorrelation Function for "{title}"'
    )
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel("Block length $m$")
    axes[1].set_ylabel(r"$\overline{\delta}(m)$")
    axes[1].set_title(
        f'Block Analysis for "{observable}"'
        if title is None
        else f'Block Analysis for "{title}"'
    )
    axes[1].legend()
    axes[1].grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()
    return results



