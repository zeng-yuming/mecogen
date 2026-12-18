"""Stage 1 for SC-islet: fitted mechanism (with its hazard correction) followed by M3 calibration."""
import numpy as np

from .. import m3
from ..datasets.scislet import SCisletCore
from ..mechanisms.scislet import fit as mfit
from ..mechanisms.scislet.model import SCisletMechanism

N_CALIB = 300


class Stage1:
    def __init__(self, mech, data, train_days, theta, qmax_correction):
        self.mech, self.data, self.train_days = mech, data, list(train_days)
        self.theta, self.qmax_correction = np.asarray(theta), np.asarray(qmax_correction)
        snaps = mech.simulate(self.theta, N_CALIB, 7, qmax_correction=self.qmax_correction)
        real = [data.cells(d) for d in self.train_days]
        self.m3 = m3.fit_m3(np.concatenate([x for x, _ in real]), np.concatenate([z for _, z in real]),
                            len(data.states), [(x, snaps[d][0]) for (x, _), d in zip(real, self.train_days)])
        train = np.isin(data.day, self.train_days)
        self.train_min, self.train_max = data.x[train].min(0), data.x[train].max(0)
        self._cache = None

    def simulate(self, n, seed):
        """Snapshots {day: (X, Z, w)} of one simulated population; the last call is cached."""
        if self._cache is None or self._cache[0] != (n, seed):
            self._cache = ((n, seed), self.mech.simulate(self.theta, n, seed, qmax_correction=self.qmax_correction))
        return self._cache[1]

    def predict(self, day, n=3000, seed=0, calibrate=True, clip_to_train=True):
        """Core-gene expression (normalized scale, float32) and state of n simulated cells at `day`.

        All days are read from one simulated population per (n, seed). Z holds the states of the
        simulated cells as they are (growth weights enter state_fractions only). clip_to_train clips
        each gene to its range over the real training-day cells, as in the input to Stage 2."""
        X, Z, _ = self.simulate(n, seed)[day]
        X = np.clip(X, 0, None)
        if calibrate:
            X = m3.apply_m3(X, Z, self.m3, seed=seed + 1)
        X = X.astype(np.float32)
        if clip_to_train:
            X = np.clip(X, self.train_min, self.train_max)
        return X, Z

    def state_fractions(self, day, n=3000, seed=0):
        """Growth-weighted percent of simulated cells in each state at `day`."""
        return self.mech.state_fractions(self.simulate(n, seed), [day])[0]

    def params(self):
        return {"train_days": self.train_days, "theta": self.theta.tolist(), "qmax_correction": self.qmax_correction.tolist()}


def fit(train_days, data=None, seed=1, hazard_budget=400):
    data = data or SCisletCore()
    mech = SCisletMechanism(data)
    p = mfit.fit(mech, data, train_days, hazard_budget=hazard_budget, seed=seed)
    return Stage1(mech, data, train_days, p["theta"], p["qmax_correction"])


def load(params, data=None):
    data = data or SCisletCore()
    return Stage1(SCisletMechanism(data), data, params["train_days"], params["theta"], params["qmax_correction"])
