import os
from itertools import product
from concurrent.futures import ProcessPoolExecutor

import numpy as np


try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f


@njit(cache=True)
def _seed_numba(seed):
    np.random.seed(seed)




@njit(cache=True)
def _evolve(n_steps, px, py, ux, uy, spin, npl, nmi, Lx, Ly, eps, beta, D, delta_t, sf):
    """evolves the system.
    px, py : positions with PBC;  ux, uy : positions 'unwrapped'
    npl, nmi : n_i^+ e n_i^- 
    """
    N = px.shape[0]
    for _ in range(n_steps):
        k = int(np.random.random() * N)
        x = px[k]
        y = py[k]
        s = spin[k]
        if sf:
            rho = npl[x, y] + nmi[x, y]
            m = npl[x, y] - nmi[x, y]
            w = np.exp(-beta * s * m / rho)
        else:
            w = 0.0
        r = np.random.random() / delta_t
        nx = x
        ny = y
        if r < w:
            if s == 1:
                npl[x, y] -= 1; nmi[x, y] += 1
            else:
                nmi[x, y] -= 1; npl[x, y] += 1
            spin[k] = -s
            continue
        elif r < w + D:
            ny = y + 1; uy[k] += 1
            if ny == Ly: ny = 0
        elif r < w + 2*D:
            ny = y - 1; uy[k] -= 1
            if ny < 0: ny = Ly - 1
        elif r < w + 2*D + D*(1 + eps*s):
            nx = x + 1; ux[k] += 1
            if nx == Lx: nx = 0
        elif r < w + 4*D:
            nx = x - 1; ux[k] -= 1
            if nx < 0: nx = Lx - 1
        else:
            continue

        if s == 1:
            npl[x, y] -= 1; npl[nx, ny] += 1
        else:
            nmi[x, y] -= 1; nmi[nx, ny] += 1
        px[k] = nx; py[k] = ny
            



###############################################################################################################################
###############################################################################################################################
###############################################################################################################################


class ActiveIsing:
    """initialization of the system
    Lx, Ly :    grid dimentions
    rho0 :      mean density (N = round(rho0*Lx*Ly)); you can also pass N
    D, eps, T : parameters (beta = 1/T)
    sf :        if False spin flip is deactivated
    init :      'disordered' (spin random), 'up' (all +1), 'down' (all -1)
    NB. time step is 1/(4D+e^beta)
    """
    def __init__(self, Lx, Ly, rho0=None, N=None, D=1.0, eps=0.9, T=1.0,
                 sf=True, init="disordered", seed=None):
        if N is None:
            if rho0 is None:
                raise ValueError("only rho0 or N")
            N = int(round(rho0 * Lx * Ly))
        if N < 1:
            raise ValueError("it must be N >= 1")
        if T <= 0:
            raise ValueError("it must be T > 0")
        self.Lx, self.Ly, self.N = int(Lx), int(Ly), int(N)
        self.D, self.eps, self.T = float(D), float(eps), float(T)
        self.beta = 1.0 / self.T
        self.sf = bool(sf)
        self.rho0 = self.N / (self.Lx * self.Ly)

        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1)[0] % (2**31 - 1))
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        _seed_numba(self.seed)

        self.px = rng.integers(0, self.Lx, self.N).astype(np.int64)
        self.py = rng.integers(0, self.Ly, self.N).astype(np.int64)
        self.ux = self.px.copy()
        self.uy = self.py.copy()
        if init == "disordered":
            self.spin = rng.choice(np.array([-1, 1], dtype=np.int64), self.N)
        elif init == "up":
            self.spin = np.ones(self.N, dtype=np.int64)
        elif init == "down":
            self.spin = -np.ones(self.N, dtype=np.int64)
        else:
            raise ValueError("init must be 'disordered', 'up' or 'down'")

        self.npl = np.zeros((self.Lx, self.Ly), dtype=np.int64)
        self.nmi = np.zeros((self.Lx, self.Ly), dtype=np.int64)
        up = self.spin == 1
        np.add.at(self.npl, (self.px[up], self.py[up]), 1)
        np.add.at(self.nmi, (self.px[~up], self.py[~up]), 1)

        self.gamma = np.exp(self.beta) if self.sf else 0.0
        self.delta_t = 1.0 / (4.0 * self.D + self.gamma)
        self.dt = self.delta_t / self.N 
        self.t = 0.0

    
    def steps_for(self, t):
        """number of steps in total simulation time, given the step deifnition"""
        return max(1, int(round(t / self.dt)))

    def step(self, n_steps):
        _evolve(int(n_steps), self.px, self.py, self.ux, self.uy, self.spin,
                self.npl, self.nmi, self.Lx, self.Ly, self.eps, self.beta,
                self.D, self.delta_t, self.sf)
        self.t += n_steps * self.dt

    def run(self, t):
        """evolves the system"""
        if t > 0:
            self.step(self.steps_for(t))


    def profiles(self):
        """rho(x), m(x): mean over y of rho_i and m_i"""
        rho_x = (self.npl + self.nmi).mean(axis=1)
        m_x = (self.npl - self.nmi).mean(axis=1)
        return rho_x, m_x

    def global_magnetization(self):
        return float(self.spin.sum()) / self.N



###############################################################################################################################
###############################################################################################################################
###############################################################################################################################



def make_filename(outdir, mode, Lx, Ly, D, eps, T, rho0):
    return os.path.join(
        outdir,
        f"aim_{mode}_Lx{Lx:g}_Ly{Ly:g}_D{D:g}_eps{eps:g}_T{T:g}_rho{rho0:g}.npz")


def load_run(outdir, mode, Lx, Ly, D, eps, T, rho0):
    """load of saved run 
    Output: dict of array"""
    fn = make_filename(outdir, mode, Lx, Ly, D, eps, T, rho0)
    if not os.path.exists(fn):
        raise FileNotFoundError(fn)
    with np.load(fn) as f:
        return {k: f[k] for k in f.files}


def load_final_profile(outdir, Lx, Ly, D, eps, T, rho0):
    """rho(x), m(x) at final step: looks for the run 'final',
    otherwise uses the last step of the run 'evolution'."""
    try:
        d = load_run(outdir, "final", Lx, Ly, D, eps, T, rho0)
        return d["rho_x"], d["m_x"]
    except FileNotFoundError:
        d = load_run(outdir, "evolution", Lx, Ly, D, eps, T, rho0)
        return d["rho_xt"][-1], d["m_xt"][-1]

    
###############################################################################################################################
###############################################################################################################################
###############################################################################################################################



def run_simulation(Lx, Ly, rho0, eps, T, t_max, D=1.0, mode="final", dt_save=1.0,
                   init="disordered", seed=None, outdir="data", save=True,
                   skip_existing=False, verbose=False):
    """Evolves the system for t_max.

    mode = 'final'     : saves only the final step configurations of rho(x), m(x)
    mode = 'evolution' : saves rho(x,t), m(x,t) every dt_save

    saves an .npz file in `outdir`; keys: rho_x, m_x  (final)  or
    t, rho_xt, m_xt (evolution, shape (n_t, Lx)), plus the run parameters.
    """
    if mode not in ("final", "evolution"):
        raise ValueError("mode must be 'final' or 'evolution'")
    fn = make_filename(outdir, mode, Lx, Ly, D, eps, T, rho0)
    if save and skip_existing and os.path.exists(fn):
        if verbose:
            print("exists so I skip it:", fn)
        return load_run(outdir, mode, Lx, Ly, D, eps, T, rho0)

    sim = ActiveIsing(Lx, Ly, rho0=rho0, D=D, eps=eps, T=T, init=init, seed=seed)
    if mode == "final":
        sim.run(t_max)
        rho_x, m_x = sim.profiles()
        data = dict(rho_x=rho_x, m_x=m_x, t_final=sim.t)
    else:
        n_rec = max(1, int(round(t_max / dt_save)))
        t = np.zeros(n_rec + 1)
        rho_xt = np.zeros((n_rec + 1, Lx), dtype=np.float32)
        m_xt = np.zeros((n_rec + 1, Lx), dtype=np.float32)
        rho_xt[0], m_xt[0] = sim.profiles()
        for k in range(1, n_rec + 1):
            sim.run(dt_save)
            t[k] = sim.t
            rho_xt[k], m_xt[k] = sim.profiles()
        data = dict(t=t, rho_xt=rho_xt, m_xt=m_xt)
    data.update(Lx=Lx, Ly=Ly, D=D, eps=eps, T=T, rho0=rho0, N=sim.N,
                t_max=t_max, seed=sim.seed, init=init)
    if save:
        os.makedirs(outdir, exist_ok=True)
        np.savez_compressed(fn, **data)
        if verbose:
            print("saved:", fn)
    return data


def _worker(kwargs):
    run_simulation(**kwargs)
    return kwargs["eps"], kwargs["T"], kwargs["rho0"]


def run_many(Lx, Ly, eps_list, T_list, rho0_list, t_max, D=1.0, mode="final",
             dt_save=1.0, init="disordered", base_seed=1234, outdir="data",
             skip_existing=True, n_jobs=1):
    """runs run_simulation over the combinations (eps, T, rho0).
    n_jobs > 1 uses more processes."""
    eps_list, T_list, rho0_list = (np.atleast_1d(a) for a in (eps_list, T_list, rho0_list))
    jobs = []
    for i, (e, T, r) in enumerate(product(eps_list, T_list, rho0_list)):
        jobs.append(dict(Lx=Lx, Ly=Ly, rho0=float(r), eps=float(e), T=float(T), t_max=t_max,
                         D=D, mode=mode, dt_save=dt_save, init=init,
                         seed=None if base_seed is None else base_seed + i,
                         outdir=outdir, save=True, skip_existing=skip_existing))
    n = len(jobs)
    if n_jobs == 1:
        for k, jb in enumerate(jobs, 1):
            print(f"[{k}/{n}] eps={jb['eps']:g}  T={jb['T']:g}  rho0={jb['rho0']:g}", flush=True)
            run_simulation(**jb)
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            for k, (e, T, r) in enumerate(ex.map(_worker, jobs), 1):
                print(f"[{k}/{n}] done with eps={e:g}  T={T:g}  rho0={r:g}", flush=True)
    print("DONE!.")


###############################################################################################################################
###############################################################################################################################
###############################################################################################################################



def single_particle_ensemble(t_max, dt_rec, eps, D=1.0, s=+1, n_real=1, Lx=10, Ly=10, seed=0):
    """Singol particle, spin flip deactivated, 'unwrapped' positions.
    Output: t (n_t,), ux (n_real, n_t), uy (n_real, n_t) with ux(0)=uy(0)=0.
    """
    init = "up" if s > 0 else "down"
    probe = ActiveIsing(Lx, Ly, N=1, D=D, eps=eps, sf=False, init=init, seed=seed)
    spr = probe.steps_for(dt_rec)                    
    n_t = int(round(t_max / (spr * probe.dt)))
    t = np.arange(n_t + 1) * spr * probe.dt
    ux = np.zeros((n_real, n_t + 1))
    uy = np.zeros((n_real, n_t + 1))
    for r in range(n_real):
        sim = ActiveIsing(Lx, Ly, N=1, D=D, eps=eps, sf=False, init=init, seed=seed + 1000 * r + 1)
        x0, y0 = sim.ux[0], sim.uy[0]
        for k in range(1, n_t + 1):
            sim.step(spr)
            ux[r, k] = sim.ux[0] - x0
            uy[r, k] = sim.uy[0] - y0
    return t, ux, uy
