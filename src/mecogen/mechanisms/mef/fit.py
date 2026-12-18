"""Fit the MEF mechanism to training-day state fractions.

fit_ctmc: Nelder-Mead on theta (33 parameters) from the initial values in params.json, minimizing
the mean squared difference of square-root state fractions (percent) over the training days that
are among the model's recorded days.
"""
import numpy as np
from scipy.optimize import minimize

N_CALIB = 200


def fit_days(mech, train_days):
    return [d for d in train_days if d in mech.record_days]


def fit_ctmc(mech, data, train_days, maxiter=150, maxfev=3000, theta0=None):
    days = fit_days(mech, train_days)
    real = np.clip(data.state_fractions(days), 0, None)

    def obj(p):
        snaps, cond = mech.simulate(p, N_CALIB, 1, record_days=days)
        sim = np.clip(mech.state_fractions(snaps, cond, days), 0, None)
        return np.concatenate([(np.sqrt(s) - np.sqrt(r)) ** 2 for s, r in zip(sim, real)]).mean()

    res = minimize(obj, mech.theta0() if theta0 is None else theta0, method="Nelder-Mead",
                   options={"maxiter": maxiter, "maxfev": maxfev, "xatol": 3e-2, "fatol": 1e-2, "adaptive": True})
    return res.x, float(res.fun)


def fit(mech, data, train_days):
    theta, _ = fit_ctmc(mech, data, train_days)
    return {"theta": theta}
