"""WOT MEF-to-iPSC evaluation as in the paper: four rolling splits (train on all days up to a cutoff,
read out one later day), pooled [41 core (log1p) | 2000 downstream] panel."""
import numpy as np

from .. import metrics

SPLITS = {"A": ([0, 2, 4, 6, 8], 9.0),
          "B": ([0, 2, 4, 6, 8, 9, 9.5], 10.5),
          "C": ([0, 2, 4, 6, 8, 9, 9.5, 10.5, 11, 12], 15.0),
          "D": ([0, 2, 4, 6, 8, 9, 9.5, 10.5, 11, 12, 15, 16], 18.0)}
TRAIN_SEEDS = [1, 11, 21, 31]
N_REAL = 3000
N_GEN_SEEDS = 3
BLUR_SCALES = [0.1, 0.3, 0.5, 1.0, 3.0, 10.0]


def stage2_recipe(seed):
    """Stage-2 training seeds: occurrence model `seed`, magnitude model `seed + 1`."""
    return {"mask_steps": 60000, "flow_steps": 30000, "mask_seed": seed, "flow_seed": seed + 1}


def gen_seeds(g):
    """Sampling seeds of generation g: (occurrence, magnitude)."""
    return 300 + g, 400 + g


def real_panel(exp, day):
    core, state, Y = exp.cells([day])
    return np.concatenate([exp.to_raw(core), Y], 1).astype(np.float32), state


def generate(stage1_core, stage1_state, gen, exp, g):
    """Full panel for one Stage-1 population: [core on log1p scale | generated downstream genes]."""
    core = np.asarray(stage1_core, np.float32)
    s_mask, s_flow = gen_seeds(g)
    Y = gen.sample(stage1_state, core, s_mask, flow_seed=s_flow)
    return np.concatenate([exp.to_raw(core), Y], 1)


def score(R_all, G, device="cpu"):
    """MMD and energy (divided by the panel width) and W2 against N_REAL real cells; KS / zero-fraction
    error against all real cells; energy_std = standardized energy distance (genes scaled by the real
    cells' mean and sd, sd floored at 0.05)."""
    R = R_all[np.random.default_rng(0).choice(len(R_all), min(N_REAL, len(R_all)), replace=False)].astype(np.float64)
    G64 = G.astype(np.float64)
    out = {"energy": metrics.energy(R, G64, device=device), "mean_KS": metrics.ks(R_all, G64),
           "zero_frac_err": metrics.zero_frac_err(R_all, G64), "W2": metrics.w2(R, G64, device=device), "width": R.shape[1]}
    for s in BLUR_SCALES:
        out[f"mmd_{s:g}x"] = metrics.mmd(R, G64, blur_scale=s, device=device)
    out["mmd"] = out["mmd_1x"]
    R32 = np.asarray(R_all, np.float32)
    rs = R32[np.random.default_rng(0).choice(len(R32), min(N_REAL, len(R32)), replace=False)]
    out["energy_std"] = float(metrics.energy_standardized(rs.astype(np.float64), G64, R32.mean(0), np.maximum(R32.std(0), 0.05)))
    return out


def real_split(R_all, day):
    """Real-vs-real reference: a random half of the real cells against (up to N_REAL of) the other half."""
    perm = np.random.default_rng(int(day * 1000)).permutation(len(R_all))
    h = len(perm) // 2
    ia, ib = perm[:h], perm[h:]
    ib = ib[np.random.default_rng(0).choice(len(ib), min(N_REAL, len(ib)), replace=False)]
    return R_all[ia], R_all[ib]
