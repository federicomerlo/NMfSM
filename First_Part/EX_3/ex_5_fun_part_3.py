
import numpy as np
import matplotlib.pyplot as plt


import ex_5_fun_part_1

random_SAW = ex_5_fun_part_1.random_SAW
is_saw = ex_5_fun_part_1.is_saw
saw_observables = ex_5_fun_part_1.saw_observables


end_move = ex_5_fun_part_1.end_move
corner_flip = ex_5_fun_part_1.corner_flip
u_reorientation = ex_5_fun_part_1.u_reorientation
pivot_rotation = ex_5_fun_part_1.pivot_rotation
cut_and_paste = ex_5_fun_part_1.cut_and_paste

run_mc = ex_5_fun_part_1.run_mc



def simulate_ensemble(
    N_values,
    L,
    M,
    mode="complete",
    local_moves=None,
    nonlocal_moves=None,
    seed=None
):
    """
    runs a Markov Chain of M MC steps for each walk.
    Output:
        results (dict): Dictionary indexed by N, containing:
            - R_ee: End-to-end squared distances, shape (L, M+1).
            - R_g: Radius of gyration, shape (L, M+1).
            - R_ee_mean: Ensemble mean of R_ee, shape (M+1,).
            - R_g_mean: Ensemble mean of R_g, shape (M+1,).
            - acceptance_all: Acceptance rates of the L chains.
    """
    rng = np.random.default_rng(seed)
    results = {}
    for N in N_values:
        print(f"\nSimulation N = {N}")
        R_ee_all = []
        R_g_all = []
        acceptance_all = []
        for l in range(L):
            print(f"  Walk {l+1}/{L}", end="\r")
            seed = int(rng.integers(0, 2**32))
            initial_walk = random_SAW(N, seed=seed)
            mc = run_mc(
                initial_walk,
                M,
                mode=mode,
                local_moves=local_moves,
                nonlocal_moves=nonlocal_moves,
                seed=seed
            )
            acceptance_all.append(mc["acceptance"])
            R_ee_all.append(mc["R_ee"])
            R_g_all.append(mc["R_g"])
        print()
        R_ee_all = np.asarray(R_ee_all)
        R_g_all = np.asarray(R_g_all)
        R_ee_mean = np.mean(R_ee_all, axis=0)
        R_g_mean = np.mean(R_g_all, axis=0)
        results[N] = {
            "R_ee": R_ee_all,
            "R_g": R_g_all,
            "R_ee_mean": R_ee_mean,
            "R_g_mean": R_g_mean,
            "acceptance_all": acceptance_all
        }
    return results




#########################################################################################################
#########################################################################################################
#########################################################################################################




def plot_mean_observables(results, colors=None):
    """
    Plots the ensemble-averaged observables as a function of MC steps.
    Args:
        results (dict): Simulation results indexed by N.
        colors (list, optional): Colors assigned to each N.
            If None, colors are automatically generated using viridis.
    plots two subplots:
        - Mean end-to-end squared distance.
        - Mean radius of gyration.
    """
    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5)
    )
    if colors is None:
        colors = plt.cm.viridis(
            np.linspace(0, 1, len(results))
        )
    if len(colors) != len(results):
        raise ValueError("The number of colors must match the number of N values.")
    for (N, data), color in zip(results.items(), colors):
        t = np.arange(len(data["R_ee_mean"]))
        axes[0].plot(
            t,
            data["R_ee_mean"],
            color=color,
            lw=1.5,
            label=f"N = {N}"
        )
        axes[1].plot(
            t,
            data["R_g_mean"],
            color=color,
            lw=1.5,
            label=f"N = {N}"
        )
    axes[0].set_xlabel("MC step")
    axes[0].set_ylabel(r"$\langle R_{ee} \rangle_L$")
    axes[0].set_title("Mean end-to-end distance")
    axes[0].grid(alpha=0.3)
    axes[0].legend(title="N")
    axes[1].set_xlabel("MC step")
    axes[1].set_ylabel(r"$\langle R_g \rangle_L$")
    axes[1].set_title("Mean radius of gyration")
    axes[1].grid(alpha=0.3)
    axes[1].legend(title="N")
    plt.tight_layout()
    plt.show()






#########################################################################################################
#########################################################################################################
#########################################################################################################





def print_mean_observables(results, start_values):
    """
    Prints the time-averaged observables for each N.
    Parms:
    results : dict
        Simulation results indexed by N. Each entry must contain:
        - "R_ee_mean"
        - "R_g_mean"
    start_values : dict
        Nested dictionary containing the starting MC steps:
        start_values["R_ee"][N]
        start_values["R_g"][N]
    """
    N_values = sorted(results.keys())
    observables = ["R_ee", "R_g"]
    for obs in observables:
        if obs not in start_values:
            raise KeyError(
                f"Missing {obs} in start_values."
            )
        if not all(N in start_values[obs] for N in N_values):
            raise ValueError(
                f"start_values['{obs}'] must contain a value for every N."
            )
    print("Mean observables after the selected MC steps:\n")
    for N in N_values:
        start_ree = int(start_values["R_ee"][N])
        start_rg = int(start_values["R_g"][N])
        R_ee_mean = np.asarray(
            results[N]["R_ee_mean"], dtype=float
        )
        R_g_mean = np.asarray(
            results[N]["R_g_mean"], dtype=float
        )
        if start_ree < 0 or start_ree >= len(R_ee_mean):
            raise ValueError(
                f"Invalid starting step for R_ee, N={N}: {start_ree}."
            )
        if start_rg < 0 or start_rg >= len(R_g_mean):
            raise ValueError(
                f"Invalid starting step for R_g, N={N}: {start_rg}."
            )
        mean_R_ee = np.mean(R_ee_mean[start_ree:])
        mean_R_g = np.mean(R_g_mean[start_rg:])
        run_means_ree = []
        run_means_rg = []
        for i in range(results[N]["R_ee"].shape[0]):
            run_means_ree.append(np.mean(results[N]["R_ee"][i, start_ree:]))
        for i in range(results[N]["R_g"].shape[0]):
            run_means_rg.append(np.mean(results[N]["R_g"][i, start_rg:])) 
        run_means_ree = np.asarray(run_means_ree) 
        run_means_rg = np.asarray(run_means_rg)
        ree_std = np.std(run_means_ree, ddof=1)
        rg_std = np.std(run_means_rg, ddof=1)
        print(f"N = {N}:")
        print(
            f"  Mean R_ee (starting from MC step {start_ree}) "
            f"= {mean_R_ee:.3f} +/- "
            f"{ree_std:.3f}"
        )
        print(
            f"  Mean R_g  (starting from MC step {start_rg}) "
            f"= {mean_R_g:.3f} +/- "
            f"{rg_std:.3f}"
        )
        print()

