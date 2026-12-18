"""SC-islet evaluation as in the paper: train on days 0-5, read out days 6 and 7 (Table 1); leave-one-day-out
folds (Table 6); pooled [45 core (log1p) | 2000 downstream] panel."""
import numpy as np

from .. import metrics

TRAIN_DAYS, TEST_DAYS = [0, 1, 2, 3, 4, 5], [6, 7]
SPLITS = {"main": ([0, 1, 2, 3, 4, 5], [6, 7]), "forecast": ([0, 1, 2, 3, 4], [5, 6, 7]),
          **{f"loto{d}": ([x for x in range(8) if x != d], [d]) for d in range(2, 8)}}
TRAIN_SEEDS = [2, 11, 21, 31]
N_GEN_SEEDS = 3
N_SUB = 2000
BLUR_SCALES = [0.1, 0.3, 0.5, 1.0, 3.0, 10.0]


def stage2_recipe(seed):
    """Stage-2 training: occurrence and magnitude models both seeded with `seed`."""
    return {"mask_steps": 30000, "flow_steps": 20000, "mask_seed": seed, "flow_seed": seed}


def gen_seeds(g):
    """Sampling seeds of generation g: (occurrence, magnitude)."""
    return 11 + 100 * g, 12 + 100 * g


def real_panel(exp, day):
    core, state, Y = exp.cells([day])
    return np.concatenate([exp.to_raw(core), Y], 1), state


def generate(stage1_core, stage1_state, gen, exp, g):
    """Full panel for one Stage-1 population: [core on log1p scale | generated downstream genes]."""
    core = np.asarray(stage1_core, np.float32)
    s_mask, s_flow = gen_seeds(g)
    Y = gen.sample(stage1_state, core, s_mask, flow_seed=s_flow)
    return np.concatenate([exp.to_raw(core), Y], 1)


def score(R_all, G_all, device="cpu"):
    """MMD and energy (divided by the panel width) and W2 on N_SUB cells of each side (one generator draws the real
    subsample, then the generated one); KS / zero-fraction error on all cells."""
    rng = np.random.default_rng(0)
    R = R_all[rng.choice(len(R_all), min(N_SUB, len(R_all)), replace=False)]
    G = G_all[rng.choice(len(G_all), min(N_SUB, len(G_all)), replace=False)]
    out = {"energy": metrics.energy(R, G, device=device), "W2": metrics.w2(R, G, device=device),
           "mean_KS": metrics.ks(R_all, G_all), "zero_frac_err": metrics.zero_frac_err(R_all, G_all), "width": R.shape[1]}
    for s in BLUR_SCALES:
        out[f"mmd_{s:g}x"] = metrics.mmd(R, G, blur_scale=s, device=device)
    out["mmd"] = out["mmd_1x"]
    return out


def real_split(R_all):
    """Real-vs-real reference: a random half of the real cells against the other half."""
    perm = np.random.default_rng(0).permutation(len(R_all))
    h = len(perm) // 2
    return R_all[perm[:h]], R_all[perm[h:]]
