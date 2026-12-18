"""Stage 1 for MEF-to-iPSC: fitted mechanism followed by M3 calibration."""
import numpy as np

from .. import m3
from ..datasets.mef import MEFCore
from ..mechanisms.mef import fit as mfit
from ..mechanisms.mef.model import MEFMechanism

N_CALIB = 200


class Stage1:
    def __init__(self, mech, data, train_days, theta):
        self.mech, self.data, self.train_days = mech, data, list(train_days)
        self.theta = np.asarray(theta)
        snaps, cond = mech.simulate(self.theta, N_CALIB, 7)
        lab = [data.labelled(d) for d in self.train_days]
        pairs = []
        for d, m in zip(self.train_days, lab):
            if d not in snaps:
                continue
            sim_X = snaps[d][0]
            if d >= mech.t_split and (cond == 1).any():
                sim_X = sim_X[cond == 1]
            pairs.append((data.x[m], sim_X))
        self.m3 = m3.fit_m3(np.concatenate([data.x[m] for m in lab]), np.concatenate([data.state[m] for m in lab]),
                            len(data.states), pairs)

    def simulate(self, day, n, seed):
        """n cells at `day`, resampled in proportion to their growth weights (2i arm after the media split)."""
        split = day >= self.mech.t_split
        snaps, cond = self.mech.simulate(self.theta, int(np.ceil(n * 2.2)) if split else n, seed)
        X, Z, w = snaps[day]
        X = np.clip(X, 0, None)
        if split:
            X, Z, w = X[cond == 1], Z[cond == 1], w[cond == 1]
        p = w / w.sum() if w.sum() > 0 else None
        idx = np.random.default_rng(seed + 97).choice(len(Z), size=n, replace=True, p=p)
        return X[idx], Z[idx]

    def predict(self, day, n=3000, seed=1000, calibrate=True):
        """Core-gene expression (normalized scale) and state of n cells at `day`."""
        X, Z = self.simulate(day, n, seed)
        return (m3.apply_m3(X, Z, self.m3, seed=seed + 1) if calibrate else X), Z

    def params(self):
        return {"train_days": self.train_days, "theta": self.theta.tolist()}


def fit(train_days, data=None):
    data = data or MEFCore()
    mech = MEFMechanism(data)
    p = mfit.fit(mech, data, train_days)
    return Stage1(mech, data, train_days, p["theta"])


def load(params, data=None):
    data = data or MEFCore()
    return Stage1(MEFMechanism(data), data, params["train_days"], params["theta"])
