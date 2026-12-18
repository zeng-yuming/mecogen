"""Fit the iPSC-CM mechanism to training-day state fractions.

fit_ctmc:               Nelder-Mead on theta (18 parameters) from the initial values in params.json.
fit_hazard_correction:  per-edge rate correction on top of the fitted theta, depending on the
                        Hill activity of the simulated core genes (CMA-ES).
"""
import numpy as np
from scipy.optimize import minimize

N_CALIB = 200


def _sqrt_err(sim, real):
    return ((np.sqrt(sim) - np.sqrt(real)) ** 2).mean()


def fit_ctmc(mech, data, train_days, maxiter=300, theta0=None):
    real = data.state_fractions(train_days)

    def obj(p):
        return _sqrt_err(mech.state_fractions(mech.simulate(p, N_CALIB, 1), train_days), real)

    res = minimize(obj, mech.theta0() if theta0 is None else theta0, method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 3e-2, "fatol": 1e-2, "adaptive": True})
    return res.x, float(res.fun)


def _rate_anchor(mech, data, train_days, theta):
    """Per-edge log-rate correction (5 values) with an L2 penalty chosen on the last training day."""
    nm = {"method": "Nelder-Mead"}

    def opts(it):
        return {"maxiter": it, "xatol": 1e-2, "fatol": 1e-3, "adaptive": True}

    def fracs(corr, days, seed=1):
        return mech.state_fractions(mech.simulate(theta, N_CALIB, seed, qmax_correction=corr), days)

    real = data.state_fractions(train_days)
    r1 = minimize(lambda p: _sqrt_err(fracs(np.exp(p[0]) * np.ones(5), train_days), real), x0=[0.0], **nm, options=opts(100))

    def q2(p):
        a, b = p
        return np.exp([a, a, a, a + b, a - b])
    r2 = minimize(lambda p: _sqrt_err(fracs(q2(p), train_days), real), x0=[r1.x[0], 0.0], **nm, options=opts(150))

    inner, val = (train_days[:-1], train_days[-1]) if len(train_days) >= 2 else (train_days, train_days[0])
    real_inner, real_val = data.state_fractions(inner), data.state_fractions([val])
    best_lam, best_err = None, np.inf
    for lam in [0.0, 0.01, 0.1, 1.0, 10.0]:
        r = minimize(lambda p: _sqrt_err(fracs(np.exp(p), inner), real_inner) + lam * np.sum(p ** 2),
                     x0=np.full(5, r2.x[0]), **nm, options=opts(200))
        err = np.abs(fracs(np.exp(r.x), [val], seed=2) - real_val).mean()
        if err < best_err:
            best_err, best_lam = err, lam
    r3 = minimize(lambda p: _sqrt_err(fracs(np.exp(p), train_days), real) + best_lam * np.sum(p ** 2),
                  x0=np.full(5, r2.x[0]), **nm, options=opts(200))
    return r3.x


def fit_hazard_correction(mech, data, train_days, theta, budget=400, seed=1, h=2.8):
    """Returns the multiplicative qmax correction (5,). seed=0 gives cma's time-based seed."""
    import cma
    anchor = _rate_anchor(mech, data, train_days, theta)
    X_pool = np.concatenate([data.x[data.day == d] for d in train_days], axis=0)
    ng = X_pool.shape[1]
    K = np.array([np.median(X_pool[X_pool[:, g] > 0, g]) if (X_pool[:, g] > 0).any() else 1.0 for g in range(ng)])
    snaps = mech.simulate(theta, N_CALIB, 3, qmax_correction=np.exp(anchor))
    X_ref = np.clip(np.concatenate([snaps[d][0] for d in train_days], axis=0).mean(axis=0), 0, None)
    act = X_ref ** h / (K ** h + X_ref ** h + 1e-12)
    real = data.state_fractions(train_days)

    def corr(flat):
        return np.exp(anchor + flat.reshape(5, ng) @ act)

    def obj(flat):
        sim = mech.state_fractions(mech.simulate(theta, N_CALIB, 1, qmax_correction=corr(flat)), train_days)
        return _sqrt_err(sim, real) + 1.0 * np.mean(flat ** 2)

    es = cma.CMAEvolutionStrategy(np.zeros(5 * ng), 0.05, {"maxfevals": budget, "verbose": -9, "seed": seed})
    es.optimize(obj)
    return corr(es.result.xbest)


def fit(mech, data, train_days, hazard_budget=400, seed=1):
    theta, _ = fit_ctmc(mech, data, train_days)
    qcorr = fit_hazard_correction(mech, data, train_days, theta, budget=hazard_budget, seed=seed)
    return {"theta": theta, "qmax_correction": qcorr}
