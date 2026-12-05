
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit



def autocorrelation(x):
    """
    Normalized Autocorrelation function rho(t), 
    calculated thanks to FFT (Wiener-Khinchin theorem)
    and 'padding' to avoid 'self loops'.
    rho(0) = 1.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        raise ValueError("series must have at least 2 data.")
    x = x - np.mean(x)
    N = len(x)
    variance_sum = np.dot(x, x)
    if variance_sum == 0:
        raise ValueError("constant series: undefined autocorrelation.")
    n_fft = 1 << (2 * N - 1).bit_length()
    spectrum = np.fft.rfft(x, n=n_fft)
    acov = np.fft.irfft(
        spectrum * np.conjugate(spectrum),
        n=n_fft
    )[:N]
    rho = acov / acov[0]
    return rho





#########################################################################################################
#########################################################################################################
#########################################################################################################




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




#########################################################################################################
#########################################################################################################
#########################################################################################################




def block_delta(x, m_max):
    """
    Calculates the error delta with Block Analysis up to m_max.
    Output:
        m_values  : block lenghts chosen
        k_values  : total number of block created given m
        delta     : error calcualted with k block of lenght m
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    if N < 4:
        raise ValueError("series is too short.")
    if m_max < 1:
        raise ValueError("m_max must be at least 1.")
    m_max = min(int(m_max), max(2, N // 10))
    m_values = np.unique(
        np.linspace(
            1, m_max,
            num=min(80, m_max)
        ).astype(int)
    )
    valid_m = []
    k_values = []
    delta_values = []
    for m in m_values:
        k = N // m
        if k < 2:
            continue
        x_used = x[:k * m]
        blocks = x_used.reshape(k, m)
        X_blocks = np.mean(blocks, axis=1)
        delta_m = np.sqrt(np.var(X_blocks) / k)
        valid_m.append(m)
        k_values.append(k)
        delta_values.append(delta_m)
    return (
        np.asarray(valid_m),
        np.asarray(k_values),
        np.asarray(delta_values)
    )




#########################################################################################################
#########################################################################################################
#########################################################################################################


def autocorrelation_analysis(R, tau_eq, delay_max, m_max, name=None,
                             title="Observable", colors=None):
    """Analysis of autocorrelation and block analysis
    Output: dictionary with:
            "name",
            "rho": autocorrelation,
            "t_star",
            "tau_1e": autocorrelation time,
            "m": block lengths,
            "k": number of blocks,
            "delta": error for the block analysis,
            "delta_plateau",
            "tau_fit".
        Plots autocorrelation function vs delay 
            and delta vs block length
    """
    R = list(R)
    n_walks = len(R)
    if name is None:
        name = [f"Walk {i+1}" for i in range(n_walks)]
    if colors is None:
        colors = [
            plt.cm.tab10(i % 10)
            for i in range(n_walks)
        ]
    if not (
        len(tau_eq) == len(name) == len(colors) == n_walks
    ):
        raise ValueError(
            "R, tau_eq, name and colors must have "
            "the same length."
        )
    if delay_max < 0 or m_max < 1:
        raise ValueError("delay_max must be non-negative and m_max >= 1.")
    def saturation_function(m, delta_fit, tau_fit):
        return delta_fit * (1 - np.exp(-m / tau_fit))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    results = []
    for i in range(n_walks):
        x = np.asarray(R[i], dtype=float)
        x = x[int(tau_eq[i]):]
        rho = autocorrelation(x)
        t = np.arange(len(rho))
        t_star, tau_1e = tau_from_1e(rho)
        mask_rho = t <= delay_max
        axes[0].plot(
            t[mask_rho],
            rho[mask_rho],
            lw=1.3,
            color=colors[i],
            label=name[i]
        )
        m_values, k_values, delta = block_delta(x, m_max)
        axes[1].plot(
            m_values,
            delta,
            "o-",
            color=colors[i],
            markersize=4,
            label=name[i]
        )
        delta_fit = np.nan
        tau_fit = np.nan
        positive = np.isfinite(delta) & (delta > 0)
        m_fit = m_values[positive]
        delta_fit_values = delta[positive]
        if len(delta_fit_values) >= 2:
            try:
                p0 = [
                    np.max(delta_fit_values),
                    np.mean(m_fit)
                ]
                popt, _ = curve_fit(
                    saturation_function,
                    m_fit,
                    delta_fit_values,
                    p0=p0,
                    bounds=([0, 1e-10], [np.inf, np.inf]),
                    maxfev=10000
                )
                delta_fit, tau_fit = popt
            except (RuntimeError, ValueError):
                pass
        print(f"\n{name[i]}:")
        if np.isfinite(tau_1e):
            print(f"2*t_1/e = {tau_1e:.4f}")
        else:
            print("2*t_1/e = NaN (intersection not found)")
        if np.isfinite(delta_fit):
            print(f"delta_fit = {delta_fit:.8g}")
        else:
            print("delta_fit = NaN (fit not available)")
        if np.isfinite(tau_fit):
            print(f"tau_fit = {tau_fit:.8g}")
        else:
            print("tau_fit = NaN (fit not available)")
        results.append({
            "name": name[i],
            "rho": rho,
            "t_star": t_star,
            "tau_1e": tau_1e,
            "m": m_values,
            "k": k_values,
            "delta": delta,
            "delta_plateau": delta_fit,
            "tau_fit": tau_fit
        })
    axes[0].axhline(
        np.exp(-1),
        color="black",
        linestyle="--",
        lw=1.2,
        label=r"$1/e$"
    )
    axes[0].axhline(0, color="black", lw=0.7)
    axes[0].set_xlim(0, delay_max)
    axes[0].set_xlabel("delay t")
    axes[0].set_ylabel(r"$\rho(t)$")
    axes[0].set_title(
        f'Normalized Autocorrelation Function for "{title}"'
    )
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].set_xlim(0, m_max)
    axes[1].set_xlabel("block length m")
    axes[1].set_ylabel(r"$\delta(m)$")
    axes[1].set_title(
        f'Block Analysis for "{title}"'
    )
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    plt.show()
    return results
