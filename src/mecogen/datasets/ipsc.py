"""iPSC-to-cardiomyocyte differentiation (GSE175634): 33 core genes, 6 states, 7 days."""
import json

import numpy as np

from ..mechanisms.ipsc.model import PARAMS
from ..paths import data_file

DAYS = [0, 1, 3, 5, 7, 11, 15]


class IPSCCore:
    """Core-gene expression of every cell, on the model's scale log1p(x) / norm_const."""

    def __init__(self, path=None, params=PARAMS):
        d = np.load(path or data_file("ipsc_core.npz"))
        self.genes = [str(g) for g in d["genes"]]
        self.states = [str(s) for s in d["states"]]
        nc = json.load(open(params))["fixed"]["norm_const"]
        self.norm_const = np.array([nc[g] for g in self.genes])
        self.x = np.log1p(d["expr"]) / self.norm_const
        self.day = d["day"].astype(np.int64)
        self.state = d["state"].astype(np.int64)
        self.cycling = d["cycling"].astype(bool)
        self.days = DAYS

    def labelled(self, day):
        return (self.day == day) & (self.state >= 0)

    def state_fractions(self, days):
        """Percent of labelled cells in each state, one row per day."""
        rows = []
        for d in days:
            c = np.bincount(self.state[self.labelled(d)], minlength=len(self.states)).astype(np.float64)
            rows.append(c / c.sum() * 100)
        return np.array(rows)

    def initial_cells(self):
        m = self.labelled(0)
        return self.x[m], self.cycling[m], self.state[m]


class IPSCExpansion:
    """Labelled cells with core genes (normalized scale, as produced by Stage 1) and downstream genes
    (log1p scale), for Stage 2."""

    def __init__(self, n_genes=2000, path=None, core=None):
        d = np.load(path or data_file(f"ipsc_expansion_{n_genes}.npz"))
        core = core or IPSCCore()
        assert [str(g) for g in d["core_genes"]] == core.genes
        self.norm_const = core.norm_const.astype(np.float32)
        self.core = d["core_X"].astype(np.float32) / self.norm_const[None, :]
        self.Y = d["target_Y"].astype(np.float32, copy=False)
        self.state = d["state"].astype(np.int64)
        self.day = d["day"].astype(np.int64)
        self.genes = [str(g) for g in d["genes"]]
        self.states = core.states
        self.days = DAYS

    def to_raw(self, core):
        return core * self.norm_const[None, :]

    def cells(self, days):
        m = np.isin(self.day, days)
        return self.core[m], self.state[m], self.Y[m]
