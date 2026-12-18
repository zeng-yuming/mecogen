"""Fit the SC-islet mechanism to training-day state fractions (day 0 is the initial condition and is not scored).

fit_ctmc:               coordinate descent with a line search on theta, from the initial values in params.json.
fit_hazard_correction:  per-edge rate correction on top of the fitted theta, depending on the
                        Hill activity of the simulated core genes (CMA-ES).
"""
import numpy as np
from scipy.optimize import minimize

N_CALIB = 300


def _sqrt_err(sim, real):
    """Squared sqrt-fraction error per (day, state), stored column-major (reductions run state by state)."""
    return (np.sqrt(np.asfortranarray(sim)) - np.sqrt(np.asfortranarray(real))) ** 2


def fit_ctmc(mech, data, train_days, sweeps=3, theta0=None):
    """Returns (theta, objective). Objective: squared sqrt-fraction error, mean + 0.05 * max, averaged over 2 seeds."""
    score = [d for d in train_days if d > 0]
    real = data.state_fractions(score)
    ne = mech.ne
    free = [i for i in range(ne) if i not in mech.inactive_edges]
    axes = free + [ne + i for i in free] + [2 * ne]

    def obj(p):
        v = []
        for s in (1, 2):
            e = _sqrt_err(mech.state_fractions(mech.simulate(p, N_CALIB, s), score), real)
            v.append(e.mean() + 0.05 * e.max())
        return float(np.mean(v))

    x = (mech.theta0() if theta0 is None else np.asarray(theta0, dtype=float)).copy()
    best = obj(x)
    grid = np.array([-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0])
    for _ in range(sweeps):
        for j in axes:
            vals = [obj(np.where(np.arange(len(x)) == j, x + o, x)) for o in grid]
            m = int(np.argmin(vals))
            if vals[m] < best - 1e-4:
                x = np.where(np.arange(len(x)) == j, x + grid[m], x)
                best = vals[m]
        grid = grid / 2
    return x, best


def _rate_anchor(mech, data, train_days, theta):
    """Per-edge log-rate correction (one value per edge) with an L2 penalty chosen on the last training day."""
    ne = mech.ne
    score = [d for d in train_days if d > 0]
    real = data.state_fractions(score)

    def opts(it):
        return {"maxiter": it, "xatol": 1e-2, "fatol": 1e-3, "adaptive": True}

    def fracs(corr, days, seed=1):
        return mech.state_fractions(mech.simulate(theta, N_CALIB, seed, qmax_correction=corr), days)

    r1 = minimize(lambda p: _sqrt_err(fracs(np.exp(p[0]) * np.ones(ne), score), real).mean(), x0=[0.0],
                  method="Nelder-Mead", options=opts(100))

    def q2(p):
        a, b = p
        v = np.full(ne, a)
        v[2] += b
        v[3] -= b
        return np.exp(v)
    r2 = minimize(lambda p: _sqrt_err(fracs(q2(p), score), real).mean(), x0=[r1.x[0], 0.0],
                  method="Nelder-Mead", options=opts(150))

    inner, val = (train_days[:-1], train_days[-1]) if len(train_days) >= 2 else (train_days, train_days[0])
    inner_score = [d for d in inner if d > 0] or [train_days[-1]]
    real_inner, real_val = data.state_fractions(inner_score), data.state_fractions([val])
    best_lam, best_err = None, np.inf
    for lam in (0.0, 0.01, 0.1, 1.0, 10.0):
        r = minimize(lambda p: _sqrt_err(fracs(np.exp(p), inner_score), real_inner).mean() + lam * np.sum(p ** 2),
                     x0=np.full(ne, r2.x[0]), method="Nelder-Mead", options=opts(200))
        err = np.abs(fracs(np.exp(r.x), [val], seed=2)[0] - real_val[0]).mean()
        if err < best_err:
            best_err, best_lam = err, lam
    r3 = minimize(lambda p: _sqrt_err(fracs(np.exp(p), score), real).mean() + best_lam * np.sum(p ** 2),
                  x0=np.full(ne, r2.x[0]), method="Nelder-Mead", options=opts(200))
    return r3.x


def fit_hazard_correction(mech, data, train_days, theta, budget=400, seed=1):
    """Returns the multiplicative qmax correction (one value per edge). seed=0 gives cma's time-based seed."""
    import cma
    anchor = _rate_anchor(mech, data, train_days, theta)
    score = [d for d in train_days if d > 0]
    real = data.state_fractions(score)
    X_pool = np.concatenate([data.cells(d)[0] for d in train_days], axis=0)
    ng, h = X_pool.shape[1], mech.h
    K = np.array([np.median(X_pool[X_pool[:, g] > 0, g]) if (X_pool[:, g] > 0).any() else 1.0 for g in range(ng)])
    snaps = mech.simulate(theta, N_CALIB, 3, qmax_correction=np.exp(anchor))
    X_ref = np.clip(np.concatenate([snaps[d][0] for d in train_days], axis=0).mean(axis=0), 0, None)
    act = X_ref ** h / (K ** h + X_ref ** h + 1e-12)

    def corr(flat):
        return np.exp(anchor + flat.reshape(mech.ne, ng) @ act)

    def obj(flat):
        sim = mech.state_fractions(mech.simulate(theta, N_CALIB, 1, qmax_correction=corr(flat)), score)
        return _sqrt_err(sim, real).mean() + 1.0 * np.mean(flat ** 2)

    es = cma.CMAEvolutionStrategy(np.zeros(mech.ne * ng), 0.05, {"maxfevals": budget, "verbose": -9, "seed": seed})
    es.optimize(obj)
    return corr(es.result.xbest)


def fit(mech, data, train_days, hazard_budget=400, seed=1):
    theta, _ = fit_ctmc(mech, data, train_days)
    qcorr = fit_hazard_correction(mech, data, train_days, theta, budget=hazard_budget, seed=seed)
    return {"theta": theta, "qmax_correction": qcorr}
