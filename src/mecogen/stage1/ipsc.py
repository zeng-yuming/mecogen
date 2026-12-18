"""Stage 1 for iPSC-CM: fitted mechanism followed by M3 calibration."""
import numpy as np

from .. import m3
from ..datasets.ipsc import IPSCCore
from ..mechanisms.ipsc import fit as mfit
from ..mechanisms.ipsc.model import IPSCMechanism

N_CALIB = 200


class Stage1:
    def __init__(self, mech, data, train_days, theta, qmax_correction):
        self.mech, self.data, self.train_days = mech, data, list(train_days)
        self.theta, self.qmax_correction = np.asarray(theta), np.asarray(qmax_correction)
        snaps = mech.simulate(self.theta, N_CALIB, 7, qmax_correction=self.qmax_correction)
        lab = [data.labelled(d) for d in self.train_days]
        self.m3 = m3.fit_m3(np.concatenate([data.x[m] for m in lab]), np.concatenate([data.state[m] for m in lab]),
                            len(data.states), [(data.x[data.day == d], snaps[d][0]) for d in self.train_days])

    def simulate(self, day, n, seed):
        X, Z = self.mech.simulate(self.theta, n, seed, qmax_correction=self.qmax_correction)[day]
        return np.clip(X, 0, None), Z

    def predict(self, day, n=3000, seed=None, calibrate=True):
        """Core-gene expression (normalized scale) and state of n cells at `day`."""
        seed = 1000 + day if seed is None else seed
        X, Z = self.simulate(day, n, seed)
        return (m3.apply_m3(X, Z, self.m3, seed=seed + 1) if calibrate else X), Z

    def params(self):
        return {"train_days": self.train_days, "theta": self.theta.tolist(), "qmax_correction": self.qmax_correction.tolist()}


def fit(train_days, data=None, seed=1, hazard_budget=400):
    data = data or IPSCCore()
    mech = IPSCMechanism(data)
    p = mfit.fit(mech, data, train_days, hazard_budget=hazard_budget, seed=seed)
    return Stage1(mech, data, train_days, p["theta"], p["qmax_correction"])


def load(params, data=None):
    data = data or IPSCCore()
    return Stage1(IPSCMechanism(data), data, params["train_days"], params["theta"], params["qmax_correction"])
