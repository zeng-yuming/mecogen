"""iPSC-CM forecasts at days 11 and 15 from training days 0-7 (Table 1), mean +- SD over training seeds.

python scripts/reproduce_ipsc.py                          # paper Stage-1 parameters, checkpoints/ipsc_2000_main_s<seed>.pt
python scripts/reproduce_ipsc.py --train                  # train generators whose checkpoint is missing (60k + 30k steps each)
python scripts/reproduce_ipsc.py --stage1 fit             # re-fit Stage 1 on the training days
python scripts/reproduce_ipsc.py --stage1 my_stage1.json  # Stage-1 parameters from a file (Stage1.params())
"""
import argparse
import json
import os

import numpy as np
import torch

from mecogen.datasets.ipsc import IPSCCore, IPSCExpansion
from mecogen.paper import fitted_stage1, ipsc as P
from mecogen.stage1 import ipsc as S1
from mecogen.stage2 import Generator

UNITS = [("mmd_x1000", "MMD x1e3", 4), ("energy", "Energy", 4), ("mean_KS", "KS", 4), ("zero_frac_err", "zero err", 4), ("W2", "W2", 2)]


def real_split(R_all, k, device):
    rng = np.random.default_rng(k)
    perm = rng.permutation(len(R_all)); h = len(perm) // 2
    a = rng.choice(perm[:h], min(P.N_REAL, h), replace=False)
    b = rng.choice(perm[h:], min(P.N_REAL, len(perm) - h), replace=False)
    return P.score(R_all[a], R_all[b], device=device)


def table_value(rows, key):
    v = [np.sqrt(2 * max(r["W2"], 0.0)) if key == "W2" else r[key] for r in rows]   # W2 reported as sqrt(2 S)
    return float(np.mean(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", default="paper", help="'paper' (fitted parameters used in the paper), 'fit', or a json file")
    ap.add_argument("--stage1-seed", type=int, default=1)
    ap.add_argument("--train-seeds", default=",".join(map(str, P.TRAIN_SEEDS)))
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--train", action="store_true", help="train generators whose checkpoint is missing")
    ap.add_argument("--n-gen", type=int, default=P.N_GEN_SEEDS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="ipsc_table1.json")
    a = ap.parse_args()

    core = IPSCCore()
    if a.stage1 == "paper":
        s1 = S1.load(fitted_stage1("ipsc"), data=core)
    elif a.stage1 == "fit":
        s1 = S1.fit(P.TRAIN_DAYS, data=core, seed=a.stage1_seed)
        json.dump(s1.params(), open(a.out.replace(".json", "_stage1.json"), "w"), indent=1)
    else:
        s1 = S1.load(json.load(open(a.stage1)), data=core)
    pred = {d: s1.predict(d, n=3000, seed=1000 + d) for d in P.READOUT_DAYS}
    exp = IPSCExpansion(2000, core=core)

    rows = []
    for seed in [int(s) for s in a.train_seeds.split(",")]:
        path = os.path.join(a.checkpoints, f"ipsc_2000_main_s{seed}.pt")
        if os.path.exists(path):
            gen = Generator.load(path, device=a.device)
        elif a.train:
            c, z, Y = exp.cells(P.TRAIN_DAYS)
            gen = Generator.fit(z, c, Y, n_states=len(exp.states), device=a.device, **P.stage2_recipe(seed))
            gen.save(path)
        else:
            raise SystemExit(f"{path} not found (use --train)")
        for d in P.READOUT_DAYS:
            R_all, _ = P.real_panel(exp, d)
            Xn, Z = pred[d]
            for g in range(a.n_gen):
                r = P.score(R_all, P.generate(Xn, Z, gen, exp, P.GEN_SEEDS[g]), device=a.device)
                rows.append({"method": "MeCoGen", "train_seed": seed, "day": d, "gen": g, **r})
    for d in P.READOUT_DAYS:
        R_all, _ = P.real_panel(exp, d)
        for k in range(5):
            rows.append({"method": "Real-Split", "day": d, "partition": k, **real_split(R_all, k, a.device)})
    json.dump(rows, open(a.out, "w"), indent=1)

    print(f"{'':12s}" + "".join(f"{lab:>14s}" for _, lab, _ in UNITS))
    rs = [r for r in rows if r["method"] == "Real-Split"]
    print(f"{'Real-Split':12s}" + "".join(f"{table_value(rs, k):14.{p}f}" for k, _, p in UNITS))
    mc = [r for r in rows if r["method"] == "MeCoGen"]
    seeds = sorted({r["train_seed"] for r in mc})
    per_seed = {k: [table_value([r for r in mc if r["train_seed"] == s], k) for s in seeds] for k, _, _ in UNITS}
    print(f"{'MeCoGen':12s}" + "".join(f"{np.mean(per_seed[k]):8.{p}f}+-{np.std(per_seed[k]):.{p}f}".rjust(14) for k, _, p in UNITS))
    print(f"({len(seeds)} training seeds x {a.n_gen} generations x days {P.READOUT_DAYS}; W2 = sqrt(2 S), blind to sparsity)")


if __name__ == "__main__":
    main()
