import numpy as np




def vertical_walk(N):
    """(0,0), (0,1), ..., (0,N-1): desorbed configuration, m = 0."""
    walk = np.zeros((N, 2), dtype=np.int32)
    walk[:, 1] = np.arange(N)
    return walk


def flat_walk(N):
    """(0,0), (1,0), ..., (N-1,0): adsorbed configuration, m = N-1."""
    walk = np.zeros((N, 2), dtype=np.int32)
    walk[:, 0] = np.arange(N)
    return walk


##########################################################################################################################
##########################################################################################################################
##########################################################################################################################



def is_saw(walk):
    walk = np.asarray(walk)
    if walk.ndim != 2 or walk.shape[1] != 2:
        return False
    if len(walk) < 2:
        return True
    if len(np.unique(walk, axis=0)) != len(walk):
        return False
    bonds = np.diff(walk, axis=0)
    return bool(np.all(np.sum(bonds**2, axis=1) == 1))


def is_positive_saw(walk):
    """checks validity of SAW, anchor is in (0,0), all monomers are in y>=0."""
    walk = np.asarray(walk)
    if not is_saw(walk):
        return False
    if walk[0, 0] != 0 or walk[0, 1] != 0:
        return False
    return bool(np.all(walk[:, 1] >= 0))



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################


def count_contacts(walk):
    """m = number of monomers with y=0, anchor excluded."""
    return int(np.count_nonzero(walk[1:, 1] == 0))


def gyration_radii_sq(walk):
    """
    Calculates the components of the radius og gyration:
      R2g_par  = (1/N) sum_i (x_i - x_CM)^2     (parallel)
      R2g_perp = (1/N) sum_i (y_i - y_CM)^2     (perpendicular)
    """
    x = walk[:, 0].astype(float)
    y = walk[:, 1].astype(float)
    return float(np.mean((x - x.mean()) ** 2)), float(np.mean((y - y.mean()) ** 2))


##########################################################################################################################
##########################################################################################################################
##########################################################################################################################

def end_move(walk, rng):
    N = len(walk)
    if N < 2:
        return None
    new_walk = walk.copy()
    i = rng.integers(N)
    if i != N - 1:
        return None
    anchor = walk[N - 2]
    directions = np.array([
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1]
    ])
    candidates = anchor + directions
    candidate = rng.choice(candidates)
    if candidate[1] < 0:
        return None
    new_walk[i] = candidate
    if not is_saw(new_walk):
        return None
    return new_walk


def corner_flip(walk, rng):
    N = len(walk)
    if N < 3:
        return None
    i = rng.integers(N)
    if i == N - 1 or i == 0:
        return None
    a = walk[i - 1]
    b = walk[i]
    c = walk[i + 1]
    v1 = b - a
    v2 = b - c
    if np.dot(v1, v2) != 0:
        return None
    candidate = a + c - b
    if candidate[1] < 0:
        return None
    if np.any(np.all(
        walk[np.arange(N) != i] == candidate,
        axis=1
    )):
        return None
    new_walk = walk.copy()
    new_walk[i] = candidate
    if not is_positive_saw(new_walk):
        return None
    return new_walk


def u_reorientation(walk, rng):
    walk = np.asarray(walk)
    N = len(walk)
    if N < 6:
        return None
    i = rng.integers(N)
    if i <= 1 or i >= N - 2:
        return None
    choice = rng.integers(2)
    if choice == 0:
        if i + 3 >= N:
            return None
        A, B, C, D, E, F = walk[i - 2:i + 4]
        c_idx = i
        d_idx = i + 1
    else:
        if i - 3 < 0:
            return None
        A, B, C, D, E, F = walk[i - 3:i + 3]
        c_idx = i - 1
        d_idx = i
    points = np.array([A, B, C, D, E, F])
    bonds = np.diff(points, axis=0)
    if not np.all(np.sum(bonds**2, axis=1) == 1):
        return None
    if A[0] == B[0] == E[0] == F[0]:
        axis = 0
    elif A[1] == B[1] == E[1] == F[1]:
        axis = 1
    else:
        return None
    other_axis = 1 - axis
    if B[other_axis] != C[other_axis]:
        return None
    if D[other_axis] != E[other_axis]:
        return None
    C_new = C.copy()
    D_new = D.copy()
    C_new[axis] = 2 * A[axis] - C[axis]
    D_new[axis] = 2 * A[axis] - D[axis]
    if np.array_equal(C_new, C) and np.array_equal(D_new, D):
        return None
    if C_new[1] < 0 or D_new[1] < 0:
        return None
    new_walk = walk.copy()
    new_walk[c_idx] = C_new
    new_walk[d_idx] = D_new
    if not is_positive_saw(new_walk):
        return None
    return new_walk

##########################################################################################################################
##########################################################################################################################
##########################################################################################################################


PIVOT_OPS = np.array([
    [[0, -1], [1, 0]],     # rotation +90
    [[0, 1], [-1, 0]],     # rotation -90
    [[-1, 0], [0, -1]],    # rotation 180
    [[-1, 0], [0, 1]],     # riflection x -> -x
    [[1, 0], [0, -1]],     # riflection y -> -y
    [[0, 1], [1, 0]],      # riflection w.r.t. the diagonal
    [[0, -1], [-1, 0]],    # riflection w.r.t. the antidiagonal
])


def pivot_move(walk, rng):
    N = len(walk)
    if N < 2:
        return None
    k = rng.integers(N)
    if k == N - 1:
        return None
    R = PIVOT_OPS[rng.integers(len(PIVOT_OPS))]
    v = walk[k + 1:] - walk[k]
    new_tail = walk[k] + v @ R.T
    if new_tail[:, 1].min() < 0:
        return None
    if np.array_equal(new_tail, walk[k + 1:]):
        return None
    candidate = walk.copy()
    candidate[k + 1:] = new_tail
    if not is_positive_saw(candidate):
        return None
    return candidate


def cut_and_paste(walk, rng):
    N = len(walk)
    if N < 3:
        return None
    k, l = rng.integers(0, N, size=2)
    k, l = sorted((k, l))
    if l - k < 2:
        return None
    segment = walk[k] + walk[l] - walk[k:l + 1][::-1]
    if segment[:, 1].min() < 0:
        return None
    if np.array_equal(segment, walk[k:l + 1]):
        return None
    candidate = walk.copy()
    candidate[k:l + 1] = segment
    if not is_positive_saw(candidate):
        return None
    return candidate


##########################################################################################################################
##########################################################################################################################
##########################################################################################################################


LOCAL_MOVES = {"end": end_move, "corner": corner_flip, "U": u_reorientation}
NONLOCAL_MOVES = {"pivot": pivot_move, "cut_paste": cut_and_paste}


##########################################################################################################################
##########################################################################################################################
##########################################################################################################################


def metropolis_step(walk, m, move, K, rng):
    """
    tries a move.
    Output (walk, m, accepted).
    """
    candidate = move(walk, rng)
    if candidate is None:
        return walk, m, False
    candidate = np.asarray(candidate, dtype=np.int32)
    m_new = count_contacts(candidate)
    dm = m_new - m
    if dm >= 0 or rng.random() < np.exp(K * dm):
        return candidate, m_new, True
    return walk, m, False



##########################################################################################################################
##########################################################################################################################
##########################################################################################################################



def run_mc(walk, M, K, local_moves, nonlocal_moves,
           equilib=0, seed=None, debug=False):
    """
    Runs the markov process (1 step = N local attempt tentativi locali + 1 non local attempt).
    the first `equilib` steps are discarded, only the following M steps are kept.
    debug=True: check validity of positive SAW after every move.

    Output: dict with final walk, series of observable and acceptance rates.
    """
    rng = np.random.default_rng(seed)
    walk = np.asarray(walk, dtype=np.int32).copy()
    if not is_positive_saw(walk):
        raise ValueError("The initial configuration is not a valid positive SAW.")
    for name, val in (("M", M), ("equilib", equilib)):
        if not isinstance(val, (int, np.integer)) or val < 0:
            raise ValueError(f"{name} must be a non-negative integer.")
    if not local_moves or not nonlocal_moves:
        raise ValueError("Both local and nonlocal moves must be defined.")
    local_names = tuple(local_moves)
    nonlocal_names = tuple(nonlocal_moves)
    keys = ([f"local:{n}" for n in local_names]
            + [f"nonlocal:{n}" for n in nonlocal_names])
    attempted = {k: 0 for k in keys}
    accepted = {k: 0 for k in keys}
    n_monomers = len(walk)
    m = count_contacts(walk)
    m_series = np.empty(M + 1, dtype=np.int32)
    rg_par2 = np.empty(M + 1)
    rg_perp2 = np.empty(M + 1)
    def check(walk, m, key):
        if not is_positive_saw(walk):
            raise RuntimeError(f"Configuration not valid after {key}.")
        if count_contacts(walk) != m:
            raise RuntimeError(f"m non coherent after {key}.")
    for t in range(equilib + M + 1):
        if t > 0:
            for _ in range(n_monomers):
                name = local_names[int(rng.integers(len(local_names)))]
                key = f"local:{name}"
                attempted[key] += 1
                walk, m, ok = metropolis_step(walk, m, local_moves[name], K, rng)
                if ok:
                    accepted[key] += 1
                    if debug:
                        check(walk, m, key)
            name = nonlocal_names[int(rng.integers(len(nonlocal_names)))]
            key = f"nonlocal:{name}"
            attempted[key] += 1
            walk, m, ok = metropolis_step(walk, m, nonlocal_moves[name], K, rng)
            if ok:
                accepted[key] += 1
                if debug:
                    check(walk, m, key)
        if t == equilib:
            attempted = {k: 0 for k in keys}
            accepted = {k: 0 for k in keys}
        if t >= equilib:
            m_series[t - equilib] = m
            rg_par2[t - equilib], rg_perp2[t - equilib] = gyration_radii_sq(walk)
    acceptance = {
        k: accepted[k] / attempted[k] if attempted[k] else np.nan
        for k in keys
    }
    return {
        "walk_final": walk,
        "m": m_series,
        "rg_par2": rg_par2,
        "rg_perp2": rg_perp2,
        "K": K,
        "attempted": attempted,
        "accepted": accepted,
        "acceptance": acceptance,
    }
