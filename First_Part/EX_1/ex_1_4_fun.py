
import numpy as np
import pandas as pd
from scipy.stats import norm
from pathlib import Path
import pickle


def run_is(
    N_values,
    mu_values,
    R=50,
    L=5.0,
    seed=12345,
    diagnostic_N=None,
    running_N=None,
    max_log_samples=200_000,
    save_prefix=None,
):
    """
    Runs a Monte Carlo study comparing direct sampling and importance
    sampling for estimating the rare-event probability P(X > L),
    where X follows a standard normal distribution.

    Output: dictionary with:
        "parameters": parameters used,
        "estimates": estimates from MC,
        "replica_ess_fraction": ESS for both "Direct" and "IS",
        "zero_probabilities_theory": theoretical probabilities of zero events,
        "diagnostics": diagnostic with number of observed events, event fraction, sampled log-contributions and ESS,
        "running": running estimates of the rare-event probability as a function of the number of samples,
        "summary": pandas DataFrame containing the statistical summary,
    """

    N_values = sorted({int(n) for n in N_values})
    mu_values = sorted({float(mu) for mu in mu_values})

    if not N_values or min(N_values) < 1:
        raise ValueError("N_values must contain positive integers.")
    if not mu_values:
        raise ValueError("mu_values cannot be empty.")
    if R < 2:
        raise ValueError("Use at least R=2 replicas to estimate the empirical SD.")

    rng = np.random.default_rng(seed)
    p = float(norm.sf(L))
    diagnostic_N = int(diagnostic_N or max(N_values))
    running_N = int(running_N or max(N_values))

    def second_moment_is(mu):
        return float(np.exp(mu**2 + norm.logsf(L + mu)))

    def ess_from_log_contributions(log_a):
        if log_a.size == 0:
            return 0.0
        z = log_a - np.max(log_a)
        weights_scaled = np.exp(z)
        return float(weights_scaled.sum()**2 / np.sum(weights_scaled**2))

    estimates = {
        "Direct": {N: np.empty(R) for N in N_values},
        "IS": {
            mu: {N: np.empty(R) for N in N_values}
            for mu in mu_values
        },
    }

    replica_ess_fraction = {
        "Direct": {N: np.empty(R) for N in N_values},
        "IS": {
            mu: {N: np.empty(R) for N in N_values}
            for mu in mu_values
        },
    }

    for N in N_values:
        for r in range(R):
            x = rng.standard_normal(N)
            event = x > L
            k = int(np.count_nonzero(event))
            estimates["Direct"][N][r] = k / N
            replica_ess_fraction["Direct"][N][r] = k / N

    for mu in mu_values:
        for N in N_values:
            for r in range(R):
                x = rng.normal(loc=mu, scale=1.0, size=N)
                x_event = x[x > L]
                if x_event.size == 0:
                    estimates["IS"][mu][N][r] = 0.0
                    replica_ess_fraction["IS"][mu][N][r] = 0.0
                else:
                    log_a = -mu * x_event + 0.5 * mu**2
                    m = np.max(log_a)
                    scaled = np.exp(log_a - m)
                    estimates["IS"][mu][N][r] = (
                        np.exp(m) * np.sum(scaled) / N
                    )
                    replica_ess_fraction["IS"][mu][N][r] = (
                        ess_from_log_contributions(log_a) / N
                    )

    rows = []
    zero_probabilities = {"Direct": {}, "IS": {mu: {} for mu in mu_values}}

    for N in N_values:
        var_one_direct = p * (1.0 - p)
        se_direct = np.sqrt(var_one_direct / N)
        zero_direct = float(np.exp(N * np.log1p(-p)))
        zero_probabilities["Direct"][N] = zero_direct

        d = estimates["Direct"][N]
        rows.append({
            "method": "Direct",
            "mu": 0.0,
            "N": N,
            "R": R,
            "mean": np.mean(d),
            "bias": np.mean(d) - p,
            "empirical_SD": np.std(d, ddof=1),
            "theoretical_SE": se_direct,
            "zero_fraction": np.mean(d == 0.0),
            "zero_probability_theory": zero_direct,
            "mean_ESS_over_N": np.mean(replica_ess_fraction["Direct"][N]),
        })

        for mu in mu_values:
            second_moment = second_moment_is(mu)
            var_one = max(second_moment - p**2, 0.0)
            se = np.sqrt(var_one / N)
            log_zero = N * norm.logcdf(L - mu)
            zero_theory = float(np.exp(log_zero))
            zero_probabilities["IS"][mu][N] = zero_theory

            vals = estimates["IS"][mu][N]
            rows.append({
                "method": "IS",
                "mu": mu,
                "N": N,
                "R": R,
                "mean": np.mean(vals),
                "bias": np.mean(vals) - p,
                "empirical_SD": np.std(vals, ddof=1),
                "theoretical_SE": se,
                "zero_fraction": np.mean(vals == 0.0),
                "zero_probability_theory": zero_theory,
                "mean_ESS_over_N": np.mean(
                    replica_ess_fraction["IS"][mu][N]
                ),
            })

    summary = pd.DataFrame(rows)
    diagnostics = {}
    for mu in mu_values:
        x = rng.normal(loc=mu, scale=1.0, size=diagnostic_N)
        x_event = x[x > L]
        log_a_all = -mu * x_event + 0.5 * mu**2
        if log_a_all.size > max_log_samples:
            chosen = rng.choice(
                log_a_all.size, size=max_log_samples, replace=False
            )
            log_a_saved = log_a_all[chosen]
        else:
            log_a_saved = log_a_all.copy()
        diagnostics[mu] = {
            "N": diagnostic_N,
            "n_events": int(x_event.size),
            "event_fraction": float(x_event.size / diagnostic_N),
            "log_a": log_a_saved,
            "ESS": ess_from_log_contributions(log_a_all),
            "ESS_over_N": (
                ess_from_log_contributions(log_a_all) / diagnostic_N
            ),
        }

    running_indices = np.unique(
        np.geomspace(1, running_N, num=min(2500, running_N)).astype(int)
    )
    running = {}

    x = rng.standard_normal(running_N)
    a = (x > L).astype(float)
    csum = np.cumsum(a)
    running["Direct"] = {
        "n": running_indices,
        "estimate": csum[running_indices - 1] / running_indices,
    }

    for mu in mu_values:
        x = rng.normal(loc=mu, scale=1.0, size=running_N)
        event = x > L
        a = np.zeros(running_N)
        if np.any(event):
            log_a = -mu * x[event] + 0.5 * mu**2
            a[event] = np.exp(log_a)

        csum = np.cumsum(a)
        running[f"IS_mu={mu:g}"] = {
            "n": running_indices,
            "estimate": csum[running_indices - 1] / running_indices,
        }

    output = {
        "parameters": {
            "L": L,
            "p": p,
            "N_values": N_values,
            "mu_values": mu_values,
            "R": R,
            "seed": seed,
            "diagnostic_N": diagnostic_N,
            "running_N": running_N,
        },
        "estimates": estimates,
        "replica_ess_fraction": replica_ess_fraction,
        "zero_probabilities_theory": zero_probabilities,
        "diagnostics": diagnostics,
        "running": running,
        "summary": summary,
    }

    if save_prefix is not None:
        prefix = Path(save_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        with open(prefix.with_suffix(".pkl"), "wb") as f:
            pickle.dump(output, f, protocol=pickle.HIGHEST_PROTOCOL)
        summary.to_csv(
            str(prefix) + "_summary.csv", index=False
        )
        print(f"Complete data saved to: {prefix.with_suffix('.pkl')}")
        print(f"Summary table saved to: {str(prefix)}_summary.csv")

    return output
