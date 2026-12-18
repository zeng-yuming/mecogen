"""Distribution metrics between a real and a generated population (cells x genes).

mmd:     Gaussian-kernel MMD (geomloss, debiased); bandwidth = blur_scale x median heuristic on the real cells.
energy:  energy distance (geomloss, debiased).
w2:      debiased entropic Sinkhorn divergence, p=2, blur=0.05, scaling=0.5 (scNODE's convention).
ks / zero_frac_err: per-gene two-sample KS statistic and |zero-fraction difference|, averaged over genes.
mmd and energy are divided by n_genes (pass n_genes=1 for the unnormalized value).
energy_standardized: energy distance 2E|X-Y| - E|X-X'| - E|Y-Y'| (pairwise Euclidean distances, cdist) on genes
    standardized by (mu, sd), each side subsampled to n_sub cells.
"""
import numpy as np
import torch
from geomloss import SamplesLoss
from scipy import stats


def _t(X, device):
    return torch.DoubleTensor(np.asarray(X)).to(device)


def median_heuristic_blur(real_X, n_sample=500, seed=0):
    from scipy.spatial.distance import cdist
    sub = real_X[np.random.default_rng(seed).choice(len(real_X), min(n_sample, len(real_X)), replace=False)]
    d2 = cdist(sub, sub, metric="sqeuclidean")
    return float(np.sqrt(np.median(d2[d2 > 0])))


def mmd(real_X, gen_X, n_genes=None, blur=None, blur_scale=1.0, device="cpu"):
    n_genes = n_genes if n_genes is not None else real_X.shape[1]
    blur = blur if blur is not None else blur_scale * median_heuristic_blur(np.asarray(real_X))
    return SamplesLoss("gaussian", blur=blur, debias=True, backend="tensorized")(_t(real_X, device), _t(gen_X, device)).item() / n_genes


def energy(real_X, gen_X, n_genes=None, device="cpu"):
    n_genes = n_genes if n_genes is not None else real_X.shape[1]
    return SamplesLoss("energy", blur=1.0, debias=True, backend="tensorized")(_t(real_X, device), _t(gen_X, device)).item() / n_genes


def w2(real_X, gen_X, device="cpu"):
    return SamplesLoss("sinkhorn", p=2, blur=0.05, scaling=0.5, debias=True, backend="tensorized")(
        _t(real_X, device), _t(gen_X, device)).item()


def energy_standardized(real_X, gen_X, mu, sd, n_sub=1500, seed=0):
    from scipy.spatial.distance import cdist
    g = np.random.default_rng(seed)
    Xs, Ys = (real_X - mu) / sd, (gen_X - mu) / sd
    if len(Xs) > n_sub:
        Xs = Xs[g.choice(len(Xs), n_sub, replace=False)]
    if len(Ys) > n_sub:
        Ys = Ys[g.choice(len(Ys), n_sub, replace=False)]
    return 2 * cdist(Xs, Ys).mean() - cdist(Xs, Xs).mean() - cdist(Ys, Ys).mean()


def ks(real_X, gen_X):
    return float(np.mean([stats.ks_2samp(real_X[:, g], gen_X[:, g])[0] for g in range(real_X.shape[1])]))


def zero_frac_err(real_X, gen_X):
    return float(np.mean(np.abs((gen_X == 0).mean(0) - (real_X == 0).mean(0))))


def state_tv(real_state, gen_state, n_states):
    p_r = np.bincount(np.asarray(real_state, int), minlength=n_states).astype(float)
    p_g = np.bincount(np.asarray(gen_state, int), minlength=n_states).astype(float)
    return float(0.5 * np.abs(p_g / max(p_g.sum(), 1) - p_r / max(p_r.sum(), 1)).sum())
