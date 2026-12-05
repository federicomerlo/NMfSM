
import numpy as np

def random_SAW(N, seed=None):
    rng = np.random.default_rng(seed)
    mosse = np.array([
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1]
    ])
    tentativi = 0
    while True:
        tentativi += 1
        walk = [(0, 0)]
        visitati = {(0, 0)}
        while len(walk) < N + 1:
            x, y = walk[-1]
            vicini = [
                (x + dx, y + dy)
                for dx, dy in mosse
            ]
            mosse_valide = [
                punto for punto in vicini
                if punto not in visitati
            ]
            if len(mosse_valide) == 0:
                break
            nuovo_punto = mosse_valide[
                rng.integers(len(mosse_valide))
            ]
            walk.append(nuovo_punto)
            visitati.add(nuovo_punto)
        if len(walk) == N + 1:
            return np.array(walk)



#########################################################################################################
#########################################################################################################
#########################################################################################################


def linear_SAW(N):
    walk = np.zeros((N, 2))
    walk[:, 0] = range(0, N, 1)
    return np.array(walk)


#########################################################################################################
#########################################################################################################
#########################################################################################################




def compact_SAW(N, beta=2.0, max_attempts=100, seed=None):
    rng = np.random.default_rng(seed)
    mosse = np.array([
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1]
    ])
    for tentativo in range(1, max_attempts + 1):
        walk = [(0, 0)]
        visitati = {(0, 0)}
        while len(walk) < N + 1:
            x, y = walk[-1]
            vicini = [
                (x + dx, y + dy)
                for dx, dy in mosse
            ]
            mosse_valide = [
                p for p in vicini
                if p not in visitati
            ]
            if len(mosse_valide) == 0:
                break
            coords = np.array(walk)
            energie = []
            for punto in mosse_valide:
                nuova_walk = np.vstack([coords, punto])
                nuovo_cm = np.mean(nuova_walk, axis=0)
                R_g2 = np.mean(
                    np.sum((nuova_walk - nuovo_cm)**2, axis=1)
                )
                Ree2 = np.sum(
                    (np.array(punto) - np.array(walk[0]))**2
                )
                E = R_g2 + 0.2 * Ree2
                energie.append(E)
            energie = np.array(energie)
            pesi = np.exp(-beta * (energie - np.min(energie)))
            probabilita = pesi / np.sum(pesi)
            indice = rng.choice(
                len(mosse_valide),
                p=probabilita
            )
            nuovo_punto = mosse_valide[indice]
            walk.append(nuovo_punto)
            visitati.add(nuovo_punto)
        if len(walk) == N + 1:
            return np.array(walk)
    raise RuntimeError("Nessuna walk completa trovata.")


#########################################################################################################
#########################################################################################################
#########################################################################################################


def is_saw(walk):
    """Verify there are no superpositions and there are only unitary """
    walk = np.asarray(walk)
    if walk.ndim != 2 or walk.shape[1] != 2:
        return False
    if len(walk) < 2:
        return True
    if len(np.unique(walk, axis=0)) != len(walk):
        return False
    bonds = np.diff(walk, axis=0)
    return np.all(np.sum(bonds**2, axis=1) == 1)




#########################################################################################################
#########################################################################################################
#########################################################################################################


def saw_observables(walk):
    walk = np.asarray(walk, dtype=float)
    N = len(walk) - 1
    R_ee = np.linalg.norm(walk[-1] - walk[0])
    cm = np.mean(walk, axis=0)
    R_g2 = np.mean(np.sum((walk - cm)**2, axis=1))
    R_g = np.sqrt(R_g2)
    return R_ee, R_g


#########################################################################################################
#########################################################################################################
#########################################################################################################


def end_move(walk, rng):
    N = len(walk)
    if N < 2:
        return None
    new_walk = walk.copy()
    i = rng.integers(N)
    if i != N-1:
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
    new_walk[i] = candidate
    if not is_saw(new_walk):
        return None
    return new_walk



#########################################################################################################
#########################################################################################################
#########################################################################################################



def corner_flip(walk, rng):
    N = len(walk)
    if N < 3:
        return None
    i = rng.integers(N)
    if i == N-1 or i == 0:
        return None
    a = walk[i - 1]
    b = walk[i]
    c = walk[i + 1]
    v1 = b - a
    v2 = b - c
    if np.dot(v1, v2) != 0:
        return None
    candidate = a + c - b
    if np.any(np.all(
        walk[np.arange(N) != i] == candidate,
        axis=1
    )):
        return None
    new_walk = walk.copy()
    new_walk[i] = candidate
    if not is_saw(new_walk):
        return None
    return new_walk



#########################################################################################################
#########################################################################################################
#########################################################################################################




def u_reorientation(walk, rng):
    walk = np.asarray(walk)
    N = len(walk)
    if N < 6:
        return None
    i = rng.integers(N)
    if i <= 1 or i >= N-2:
        return None
    choice = rng.integers(2)
    if choice == 0:
        if i + 3 >= N:
            return None
        A, B, C, D, E, F = walk[i-2:i+4]
        c_idx = i
        d_idx = i + 1
    else:
        if i - 3 < 0:
            return None
        A, B, C, D, E, F = walk[i-3:i+3]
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
    new_walk = walk.copy()
    new_walk[c_idx] = C_new
    new_walk[d_idx] = D_new
    if not is_saw(new_walk):
        return None
    return new_walk


#########################################################################################################
#########################################################################################################
#########################################################################################################


def pivot_rotation(walk, rng):
    N = len(walk)
    if N < 2:
        return None
    k = rng.integers(N)
    if k == N - 1:
        return None
    angle = rng.choice([90, -90, 180])
    if angle == 90:
        R = np.array([[0, -1],
                      [1,  0]])
    elif angle == -90:
        R = np.array([[0,  1],
                      [-1, 0]])
    else:
        R = np.array([[-1,  0],
                      [ 0, -1]])
    candidate = walk.copy()
    v = walk[k + 1:] - walk[k]
    candidate[k + 1:] = walk[k] + v @ R.T
    if not is_saw(candidate):
        return None
    return candidate


#########################################################################################################
#########################################################################################################
#########################################################################################################

def cut_and_paste(walk, rng):
    N = len(walk)
    if N < 3:
        return None
    k, l = rng.integers(0, N, size=2)
    k, l = sorted((k, l))
    if l - k < 2:
        return None
    candidate = walk.copy()
    candidate[k:l + 1] = [
        walk[k] + walk[l] - walk[k + l - i]
        for i in range(k, l + 1)
    ]
    if not is_saw(candidate):
        return None
    return candidate



#########################################################################################################
#########################################################################################################
#########################################################################################################



def run_mc(walk, M, mode="complete",
           local_moves=None, nonlocal_moves=None,
           seed=None, check_every_proposal=True):
    rng = np.random.default_rng(seed)
    walk = np.asarray(walk, dtype=np.int32).copy()
    if not is_saw(walk):
        raise ValueError("The initial configuration is not a valid SAW.")
    if mode not in ("local", "nonlocal", "complete"):
        raise ValueError(
            "mode must be 'local', 'nonlocal' or 'complete'."
        )
    if not isinstance(M, (int, np.integer)) or M < 0:
        raise ValueError("M must be a non-negative integer.")
    local_moves = {} if local_moves is None else dict(local_moves)
    nonlocal_moves = {} if nonlocal_moves is None else dict(nonlocal_moves)
    if mode in ("local", "complete") and not local_moves:
        raise ValueError("No local moves defined.")
    if mode in ("nonlocal", "complete") and not nonlocal_moves:
        raise ValueError("No nonlocal moves defined.")
    local_names = tuple(local_moves)
    nonlocal_names = tuple(nonlocal_moves)
    move_functions = {}
    if mode in ("local", "complete"):
        move_functions.update({
            f"local:{n}": f for n, f in local_moves.items()
        })
    if mode in ("nonlocal", "complete"):
        move_functions.update({
            f"nonlocal:{n}": f for n, f in nonlocal_moves.items()
        })
    attempted = {name: 0 for name in move_functions}
    accepted = {name: 0 for name in move_functions}
    R_ee = np.empty(M + 1, dtype=np.float64)
    R_g = np.empty(M + 1, dtype=np.float64)
    R_ee[0], R_g[0] = saw_observables(walk)
    n_monomers = len(walk)
    for t in range(1, M + 1):
        if mode in ("local", "complete"):
            for _ in range(n_monomers):
                name = local_names[int(rng.integers(len(local_names)))]
                key = f"local:{name}"
                attempted[key] += 1
                candidate = local_moves[name](walk, rng)
                if candidate is not None:
                    candidate = np.asarray(candidate, dtype=np.int32)
                    valid = is_saw(candidate) if check_every_proposal else True
                    if valid:
                        walk = candidate
                        accepted[key] += 1
        if mode in ("nonlocal", "complete"):
            name = nonlocal_names[int(rng.integers(len(nonlocal_names)))]
            key = f"nonlocal:{name}"
            attempted[key] += 1
            candidate = nonlocal_moves[name](walk, rng)
            if candidate is not None:
                candidate = np.asarray(candidate, dtype=np.int32)
                valid = is_saw(candidate) if check_every_proposal else True
                if valid:
                    walk = candidate
                    accepted[key] += 1
        R_ee[t], R_g[t] = saw_observables(walk)
    acceptance = {
        name: accepted[name] / attempted[name] if attempted[name] else np.nan
        for name in move_functions
    }
    return {
        "walk_final": walk,
        "R_ee": R_ee,
        "R_g": R_g,
        "attempted": attempted,
        "accepted": accepted,
        "acceptance": acceptance
    }


