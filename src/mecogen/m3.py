"""M3 calibration of mechanistic core-gene output, fitted on training days only:
state-conditioned on-rates, state-conditioned pools of positive values, and a per-gene
quantile shift between real and simulated training-day distributions."""
import numpy as np
from scipy import stats
from scipy.interpolate import interp1d

U_GRID = np.linspace(0.02, 0.98, 49)


def _zero(u):
    return np.zeros_like(u)


def fit_m3(X_train, Z_train, n_states, day_pairs, min_real=5):
    """X_train, Z_train: real labelled training cells (normalized scale) and their states.
    day_pairs: one (real_X_day, sim_X_day) pair per training day, used for the quantile shift."""
    ng = X_train.shape[1]
    B_train = X_train > 0
    on_rate = np.zeros((n_states, ng))
    pos_vals = {}
    for si in range(n_states):
        m = Z_train == si
        on_rate[si] = B_train[m].mean(axis=0) if m.any() else 0.0
        for gi in range(ng):
            v = X_train[m, gi]
            pos_vals[(si, gi)] = v[v > 0]
    shift = []
    for gi in range(ng):
        deltas, w = [], []
        for real_X, sim_X in day_pairs:
            rv = real_X[:, gi]
            if len(rv) < min_real:
                continue
            deltas.append(np.quantile(rv, U_GRID) - np.quantile(sim_X[:, gi], U_GRID))
            w.append(np.sqrt(len(rv)))
        if not deltas:
            shift.append(_zero)
            continue
        w = np.array(w) / np.sum(w)
        dg = np.tensordot(w, np.array(deltas), axes=(0, 0))
        shift.append(interp1d(U_GRID, dg, kind="linear", bounds_error=False, fill_value=(dg[0], dg[-1])))
    return {"on_rate": on_rate, "pos_vals": pos_vals, "shift": shift}


def _quantile_shift(v, fn):
    ranks = (stats.rankdata(v, method="average") - 0.5) / len(v)
    return np.clip(v + fn(ranks), 0, None)


def apply_m3(X, Z, cal, seed=0, on_rate=True, quantile_shift=True):
    ng = X.shape[1]
    g = np.random.default_rng(seed)
    B0 = X > 0
    if on_rate:
        B = np.zeros_like(B0)
        for si in np.unique(Z):
            idx = np.where(Z == si)[0]
            B[idx] = g.random((len(idx), ng)) < cal["on_rate"][si]
    else:
        B = B0.copy()
    Xq = np.column_stack([_quantile_shift(X[:, gi], cal["shift"][gi]) for gi in range(ng)]) if quantile_shift else X
    out = np.zeros_like(X)
    for gi in range(ng):
        keep = B0[:, gi] & B[:, gi]
        out[keep, gi] = Xq[keep, gi]
        flip = (~B0[:, gi]) & B[:, gi]
        if flip.any():
            for si in np.unique(Z[flip]):
                idx = np.where(flip & (Z == si))[0]
                pool = cal["pos_vals"].get((si, gi), np.array([]))
                if len(pool) and len(idx):
                    out[idx, gi] = g.choice(pool, size=len(idx), replace=True)
    return np.clip(out, 0, None)
