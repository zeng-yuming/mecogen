"""MEF-to-iPSC reprogramming (Schiebinger et al. 2019, Waddington-OT): 41 core genes, 6 states.

Days before the day-8.25 media split are the pooled doxycycline (Dox) arm; from day 8.25 on the
culture is split into serum and 2i, and only the 2i arm is used.
"""
import json

import numpy as np

from ..mechanisms.mef.model import PARAMS
from ..paths import data_file

T_SPLIT = 8.25


class MEFCore:
    """Core-gene expression of every cell, on the model's normalized scale log1p(x) / c with the
    per-gene constants c of the mechanism's params.json."""

    def __init__(self, path=None, params=PARAMS):
        d = np.load(path or data_file("mef_core.npz"))
        self.genes = [str(g) for g in d["genes"]]
        self.states = [str(s) for s in d["states"]]
        self.conds = [str(c) for c in d["conds"]]
        p = json.load(open(params)) if isinstance(params, str) else params
        assert p["fixed"]["genes"] == self.genes
        self.norm_const = np.array(p["fixed"]["norm_const"], dtype=np.float32)
        self.x = (np.log1p(d["expr"]) / self.norm_const[None, :]).astype(np.float32)
        self.day = d["day"]
        self.cond = d["cond"].astype(np.int64)
        self.state = d["state"].astype(np.int64)
        self.cycling = d["cycling"].astype(bool)
        self.days = sorted(set(self.day[~np.isnan(self.day)].tolist()))

    def cond_of_day(self, day):
        return self.conds.index("Dox" if day < T_SPLIT else "2i")

    def labelled(self, day):
        """Labelled cells of `day` in the arm used for that day."""
        return (self.day == day) & (self.cond == self.cond_of_day(day)) & (self.state >= 0)

    def state_fractions(self, days):
        """Percent of labelled cells in each state, one row per day."""
        rows = []
        for d in days:
            c = np.bincount(self.state[self.labelled(d)], minlength=len(self.states)).astype(np.float64)
            rows.append(c / c.sum() * 100)
        return np.array(rows)

    def initial_cells(self):
        """Day-0 cells: expression and cell-cycle status."""
        m = self.day == 0
        return self.x[m], self.cycling[m]


class MEFExpansion:
    """Labelled cells with core genes (normalized scale, as produced by Stage 1) and downstream genes
    (log1p scale), for Stage 2. Dox arm before the media split, 2i arm after it."""

    def __init__(self, n_genes=2000, path=None, params=PARAMS):
        d = np.load(path or data_file(f"mef_expansion_{n_genes}.npz"))
        p = json.load(open(params)) if isinstance(params, str) else params
        assert [str(g) for g in d["core_genes"]] == p["fixed"]["genes"]
        assert [str(s) for s in d["states"]] == p["fixed"]["states"]
        self.norm_const = np.array(p["fixed"]["norm_const"], dtype=np.float32)
        self.core = d["core_X"].astype(np.float32) / self.norm_const[None, :]
        self.Y = d["target_Y"].astype(np.float32, copy=False)
        self.state = d["state"].astype(np.int64)
        self.day = d["day"].astype(np.float64)
        self.cond = d["cond"].astype(str)
        self.genes = [str(g) for g in d["genes"]]
        self.states = p["fixed"]["states"]
        self.days = sorted(set(self.day.tolist()))

    def to_raw(self, core):
        return core * self.norm_const[None, :]

    def cells(self, days):
        m = np.isin(self.day, days)
        return self.core[m], self.state[m], self.Y[m]
