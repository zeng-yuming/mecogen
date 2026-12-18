"""iPSC-CM evaluation as in the paper: pooled [33 core (log1p) | 2000 downstream] panel."""
import numpy as np

from .. import metrics

TRAIN_DAYS, READOUT_DAYS = [0, 1, 3, 5, 7], [11, 15]
TRAIN_SEEDS = [2, 11, 21, 31]
GEN_SEEDS = [9000, 9001, 9002, 9003, 9004]
N_GEN_SEEDS = 3
N_REAL = 3000


def stage2_recipe(seed):
    """Stage-2 training seeds: occurrence model `seed`, magnitude model `seed + 1`."""
    return {"mask_steps": 60000, "flow_steps": 30000, "mask_seed": seed, "flow_seed": seed + 1}


STAGE2 = stage2_recipe(2)


def real_panel(exp, day):
    core, state, Y = exp.cells([day])
    return np.concatenate([exp.to_raw(core).astype(np.float32), Y], 1), state


def score(R_all, G, device="cpu", blur_scales=(0.5, 3.0, 10.0)):
    """MMD x1e3 and energy (n_genes=1) and W2 against 3000 real cells; KS / zero-fraction error against all real cells."""
    R = R_all[np.random.default_rng(0).choice(len(R_all), min(N_REAL, len(R_all)), replace=False)].astype(np.float64)
    G = G.astype(np.float64)
    out = {"mmd_x1000": metrics.mmd(R, G, n_genes=1, device=device) * 1000,
           "energy": metrics.energy(R, G, n_genes=1, device=device),
           "W2": metrics.w2(R, G, device=device),
           "mean_KS": metrics.ks(R_all, G), "zero_frac_err": metrics.zero_frac_err(R_all, G)}
    for s in blur_scales:
        out[f"mmd_{s:g}x"] = metrics.mmd(R, G, n_genes=1, blur_scale=s, device=device) * 1000
    return out


def generate(stage1_core, stage1_state, gen, exp, seed):
    """Full panel for one Stage-1 population: [core on log1p scale | generated downstream genes]."""
    Y = gen.sample(stage1_state, stage1_core, seed)
    return np.concatenate([exp.to_raw(np.asarray(stage1_core, np.float32)), Y], 1)
