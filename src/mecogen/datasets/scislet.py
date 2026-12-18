"""SC-islet stage-5 endocrine induction (Veres et al. 2019, GSE114412): 45 core genes, 7 states, days 0-7."""
import json
import os

import numpy as np

from ..paths import data_file

DAYS = [0, 1, 2, 3, 4, 5, 6, 7]
PARAMS = os.path.join(os.path.dirname(__file__), "..", "mechanisms", "scislet", "params.json")


class SCisletCore:
    """Core-gene expression of every cell, on the model's normalized scale log1p(x) / norm_const (float32)."""

    def __init__(self, path=None, params=PARAMS):
        d = np.load(path or data_file("scislet_core.npz"))
        self.genes = [str(g) for g in d["genes"]]
        self.states = [str(s) for s in d["states"]]
        expr = d["expr"]
        nc = (json.load(open(params)) if isinstance(params, str) else params)["fixed"]["norm_const"]
        self.norm_const = np.array([nc[g] for g in self.genes], dtype=np.float32)
        self.x = (np.log1p(expr) / self.norm_const[None, :]).astype(np.float32)
        self.day = d["day"].astype(np.int64)
        self.state = d["state"].astype(np.int64)
        self.mki67_on = expr[:, self.genes.index("MKI67")] > 0
        self.days = DAYS

    def cells(self, day):
        """Expression (float64) and state of every cell sampled on `day`."""
        m = self.day == day
        return self.x[m].astype(float), self.state[m]

    def state_fractions(self, days):
        """Percent of cells in each state, one row per day."""
        rows = []
        for d in days:
            sel = self.day == d
            rows.append(np.bincount(self.state[sel], minlength=len(self.states)) / sel.sum() * 100)
        return np.array(rows)

    def initial_cells(self):
        """Day-0 cells: expression, cycling flag (MKI67 detected), state."""
        m = self.day == 0
        return self.x[m], self.mki67_on[m], self.state[m]


class SCisletExpansion:
    """All cells with core genes (normalized scale, as produced by Stage 1) and downstream genes
    (log1p scale), for Stage 2."""

    def __init__(self, n_genes=2000, path=None, core=None):
        d = np.load(path or data_file(f"scislet_expansion_{n_genes}.npz"))
        core = core or SCisletCore()
        assert np.array_equal(d["day"], core.day) and np.array_equal(d["state"], core.state)
        self.norm_const = core.norm_const
        self.core = core.x
        self.Y = d["target_Y"].astype(np.float32)
        self.state, self.day = core.state, core.day
        self.genes = [str(g) for g in d["genes"]]
        self.states = core.states
        self.days = DAYS

    def to_raw(self, core):
        return (np.asarray(core, np.float32) * self.norm_const[None, :]).astype(np.float32)

    def cells(self, days):
        m = np.isin(self.day, days)
        return self.core[m], self.state[m], self.Y[m]
