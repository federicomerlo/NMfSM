
import numpy as np
import matplotlib.pyplot as plt

import ex_5_fun_part_1
is_saw = ex_5_fun_part_1.is_saw

end_move = ex_5_fun_part_1.end_move
corner_flip = ex_5_fun_part_1.corner_flip
u_reorientation = ex_5_fun_part_1.u_reorientation
pivot_rotation = ex_5_fun_part_1.pivot_rotation
cut_and_paste = ex_5_fun_part_1.cut_and_paste

run_mc = ex_5_fun_part_1.run_mc

saw_observables = ex_5_fun_part_1.saw_observables



def linear_SAW(N, p_straight=None, c=2.0,
               max_attempts=10000, rng=None):
    """Generate a linear self-avoiding walk"""
    if not isinstance(N, (int, np.integer)) or N < 1:
        raise ValueError("N must be a positive integer.")
    if rng is None:
        rng = np.random.default_rng()
    if p_straight is None:
        p_straight = 1.0 - c / N
    p_straight = np.clip(p_straight, 0.0, 1.0)
    moves = np.array([
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1]
    ])
    for attempt in range(max_attempts):
        walk = [(0, 0)]
        visited = {(0, 0)}
        direction = moves[rng.integers(4)]
        first_point = tuple(direction)
        walk.append(first_point)
        visited.add(first_point)
        while len(walk) < N + 1:
            current = np.array(walk[-1])
            previous = np.array(walk[-2])
            direction = current - previous
            preferred = tuple(current + direction)
            candidates = [
                tuple(current + move)
                for move in moves
                if tuple(current + move) not in visited
            ]
            if len(candidates) == 0:
                break
            if preferred in candidates:
                other_candidates = [
                    p for p in candidates
                    if p != preferred
                ]
                if len(other_candidates) > 0:
                    if rng.random() < p_straight:
                        new_point = preferred
                    else:
                        idx = rng.integers(len(other_candidates))
                        new_point = other_candidates[idx]
                else:
                    new_point = preferred
            else:
                idx = rng.integers(len(candidates))
                new_point = candidates[idx]
            walk.append(new_point)
            visited.add(new_point)
        if len(walk) == N + 1:
            return np.asarray(walk, dtype=np.int32)
    raise RuntimeError(
        "Unable to generate a complete linear SAW."
    )



#########################################################################################################
#########################################################################################################
#########################################################################################################




def generate_SAW(N, family="random", beta=5.0,
                 p_straight=None, c=2.0,
                 max_attempts=10000, rng=None):
    """Generate a self-avoiding walk from a selected family"""
    if family not in ("linear", "random", "compact"):
        raise ValueError("Unrecognized walk family.")
    if not isinstance(N, (int, np.integer)) or N < 1:
        raise ValueError("N must be a positive integer.")
    if rng is None:
        rng = np.random.default_rng()
    if family == "linear":
        return linear_SAW(
            N,
            p_straight=p_straight,
            c=c,
            max_attempts=max_attempts,
            rng=rng
        )
    moves = np.array([
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1]
    ])
    for attempt in range(max_attempts):
        walk = [(0, 0)]
        visited = {(0, 0)}
        while len(walk) < N + 1:
            x, y = walk[-1]
            candidates = [
                (x + dx, y + dy)
                for dx, dy in moves
                if (x + dx, y + dy) not in visited
            ]
            if not candidates:
                break
            if family == "random":
                idx = rng.integers(len(candidates))
            else:
                coords = np.asarray(walk, dtype=float)
                energies = []
                for point in candidates:
                    new_walk = np.vstack([
                        coords,
                        np.asarray(point)
                    ])
                    Ree, Rg = saw_observables(new_walk)
                    E = Ree**2 + 0.2 * Rg**2
                    energies.append(E)
                energies = np.asarray(energies)
                logits = -beta * (
                    energies - energies.min()
                ) / max(N**2, 1)
                weights = np.exp(logits)
                probabilities = weights / weights.sum()
                idx = rng.choice(
                    len(candidates),
                    p=probabilities
                )
            new_point = candidates[idx]
            walk.append(new_point)
            visited.add(new_point)
        if len(walk) == N + 1:
            return np.asarray(walk, dtype=np.int32)
    raise RuntimeError("No complete SAW found.")



#########################################################################################################
#########################################################################################################
#########################################################################################################


def generate_families(N, L,
                      c=2.0,
                      beta_compact=8.0,
                      max_attempts=100000,
                      seed=None):
    """
    Generate linear, random and compact SAW families.
    Returns a dictionary containing the walks, their observables
    (Ree and Rg), and the number of generation attempts.
    """
    if not isinstance(N, (int, np.integer)) or N < 1:
        raise ValueError("N must be a positive integer.")
    if not isinstance(L, (int, np.integer)) or L < 1:
        raise ValueError("L must be a positive integer.")
    rng = np.random.default_rng(seed)
    families = {}
    parameters = {
        "linear": {
            "beta": 0.0,
            "accept": lambda Ree, Rg:
                Ree >= 0.65 * N and Rg >= 0.18 * N
        },
        "random": {
            "beta": 0.0,
            "accept": lambda Ree, Rg: True
        },
        "compact": {
            "beta": beta_compact,
            "accept": lambda Ree, Rg:
                Ree <= 2.0 * np.sqrt(N)
                and Rg <= 0.8 * np.sqrt(N)
        }
    }
    for family, params in parameters.items():
        walks = []
        observables = []
        attempts = 0
        while len(walks) < L and attempts < max_attempts:
            attempts += 1
            try:
                walk = generate_SAW(
                    N,
                    family=family,
                    beta=params["beta"],
                    c=c,
                    rng=rng
                )
            except RuntimeError:
                continue
            Ree, Rg = saw_observables(walk)
            if params["accept"](Ree, Rg):
                walks.append(walk)
                observables.append([Ree, Rg])
        if len(walks) < L:
            raise RuntimeError(
                f"Generated only {len(walks)} "
                f"configurations for {family}."
            )
        families[family] = {
            "walks": np.stack(walks),
            "observables": np.asarray(observables),
            "attempts": attempts
        }
    return families



#########################################################################################################
#########################################################################################################
#########################################################################################################




def run_family_ensembles(families, M, mode="complete",
                         local_moves=None, nonlocal_moves=None,
                         seed=None, check_every_proposal=True):
    """
    Run a simulation for every SAW of every family 
    Output: for each family:
      R_ee, R_g: array (L, M+1),
      walk_final: array (L, n_monomers, 2),
      acceptance: dict of acceptance rates.
    """
    seed_sequence = np.random.SeedSequence(seed)
    output = {}
    for family, data in families.items():
        initial_walks = np.asarray(data["walks"])
        L = len(initial_walks)
        child_seeds = seed_sequence.spawn(L)
        ree = np.empty((L, M + 1), dtype=np.float64)
        rg = np.empty((L, M + 1), dtype=np.float64)
        final_walks = np.empty_like(initial_walks, dtype=np.int32)
        acceptance_rows = []
        for j, (walk0, child_seed) in enumerate(zip(initial_walks, child_seeds)):
            result = run_mc(
                walk0, M, mode=mode,
                local_moves=local_moves,
                nonlocal_moves=nonlocal_moves,
                seed=child_seed,
                check_every_proposal=check_every_proposal,
            )
            ree[j] = result["R_ee"]
            rg[j] = result["R_g"]
            final_walks[j] = result["walk_final"]
            acceptance_rows.append(result["acceptance"])
        acceptance = {
            key: np.asarray([row[key] for row in acceptance_rows], dtype=float)
            for key in acceptance_rows[0]
        } if acceptance_rows else {}
        output[family] = {
            "R_ee": ree,
            "R_g": rg,
            "walk_final": final_walks,
            "acceptance": acceptance,
        }
    return output



#########################################################################################################
#########################################################################################################
#########################################################################################################



def plot_family_timeseries(mc_data, colors=None, alpha=0.18,
                           linewidth=0.8, mean_linewidth=2.8,
                           tau_eq=None):
    """
    Plot the time evolution of R_ee and R_g for each family.
    Returns two figures (fig_ree, fig_rg) and prints the
    temporal averages of the mean curves from min_step onwards.
    """
    if not mc_data:
        raise ValueError("mc_data is empty.")
    families = list(mc_data)
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    if colors is None:
        colors = {
            fam: default_colors[i % len(default_colors)]
            for i, fam in enumerate(families)
        }
    def _make_figure(variable, ylabel):

        fig, axes = plt.subplots(
            1, len(families),
            figsize=(6 * len(families), 4.5),
            squeeze=False,
            sharex=True
        )
        for ax, family in zip(axes[0], families):
            values = np.asarray(mc_data[family][variable])
            if tau_eq == None:
                min_step = 0
            if tau_eq != None:
                min_step = tau_eq[variable]
            if values.ndim != 2:
                raise ValueError(
                    f"{family}/{variable} must have shape (L, M+1)."
                )
            if min_step >= values.shape[1]:
                raise ValueError(
                    f"min_step must be smaller than the number "
                    f"of steps for {family}/{variable}."
                )
            steps = np.arange(values.shape[1])
            color = colors[family]
            for trajectory in values:
                ax.plot(
                    steps, trajectory,
                    color=color,
                    alpha=alpha,
                    linewidth=linewidth
                )
            run_means = []
            for i in range(values.shape[0]):
                run_means.append(np.mean(values[i, min_step:]))
            run_means = np.asarray(run_means)
            mean_curve = values.mean(axis=0)
            temporal_mean = mean_curve[min_step:].mean()
            variable_std = np.std(run_means, ddof=1)
            print(
                f"{family} - {variable}: "
                f"mean from step {min_step} onwards = "
                f"{temporal_mean:.3f} +/- "
                f"{variable_std:.3f}"
            )
            ax.plot(
                steps, mean_curve,
                color=color,
                alpha=1.0,
                linewidth=mean_linewidth,
                label="Mean"
            )
            ax.set_title(
                f"{family} (L={values.shape[0]})"
            )
            ax.set_xlabel("MC step")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
            ax.legend()
        fig.tight_layout()
        return fig
    fig_ree = _make_figure("R_ee", r"$R_{ee}$")
    fig_rg = _make_figure("R_g", r"$R_g$")
    return fig_ree, fig_rg

