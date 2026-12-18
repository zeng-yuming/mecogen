"""WOT MEF-to-iPSC forecasts on the four rolling splits (Table 1 and the per-split Table 7), mean +- SD over training seeds.

python scripts/reproduce_mef.py                          # paper Stage-1 parameters, checkpoints/mef_2000_<split>_s<seed>.pt
python scripts/reproduce_mef.py --train                  # train generators whose checkpoint is missing (60k + 30k steps each)
python scripts/reproduce_mef.py --stage1 fit             # re-fit Stage 1 on each split's training days
"""
import argparse
import json
import os

import numpy as np
import torch

from mecogen.datasets.mef import MEFCore, MEFExpansion
from mecogen.paper import fitted_stage1, mef as P
from mecogen.stage1 import mef as S1
from mecogen.stage2 import Generator

UNITS = [("mmd", "MMD x1e3", 1e3, 4), ("energy_std", "Energy", 1, 3), ("mean_KS", "KS", 1, 3), ("zero_frac_err", "zero err", 1, 3),
         ("W2", "W2", 1, 2)]


def value(rows, key, scale):
    v = [np.sqrt(2 * max(r["W2"], 0.0)) if key == "W2" else r[key] * scale for r in rows]   # W2 reported as sqrt(2 S)
    return float(np.mean(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", default="paper", help="'paper' (fitted parameters used in the paper) or 'fit'")
    ap.add_argument("--splits", default="A,B,C,D")
    ap.add_argument("--train-seeds", default=",".join(map(str, P.TRAIN_SEEDS)))
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--train", action="store_true", help="train generators whose checkpoint is missing")
    ap.add_argument("--n-gen", type=int, default=P.N_GEN_SEEDS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="mef_table1.json")
    a = ap.parse_args()

    core, exp = MEFCore(), MEFExpansion(2000)
    splits, seeds = a.splits.split(","), [int(s) for s in a.train_seeds.split(",")]
    rows = []
    for name in splits:
        td, day = P.SPLITS[name]
        s1 = S1.load(fitted_stage1("mef", name), data=core) if a.stage1 == "paper" else S1.fit(td, data=core)
        Xn, Z = s1.predict(day, n=3000, seed=1000)
        R_all, _ = P.real_panel(exp, day)
        for seed in seeds:
            path = os.path.join(a.checkpoints, f"mef_2000_{name}_s{seed}.pt")
            if os.path.exists(path):
                gen = Generator.load(path, device=a.device)
            elif a.train:
                c, z, Y = exp.cells(td)
                gen = Generator.fit(z, c, Y, n_states=len(exp.states), core_raw=exp.to_raw(c), device=a.device, **P.stage2_recipe(seed))
                gen.save(path)
            else:
                raise SystemExit(f"{path} not found (use --train)")
            for g in range(a.n_gen):
                rows.append({"method": "MeCoGen", "split": name, "train_seed": seed, "gen": g,
                             **P.score(R_all, P.generate(Xn, Z, gen, exp, g), device=a.device)})
        rows.append({"method": "Real-Split", "split": name, **P.score(*P.real_split(R_all, day), device=a.device)})
    json.dump(rows, open(a.out, "w"), indent=1)

    mc, rs = [r for r in rows if r["method"] == "MeCoGen"], [r for r in rows if r["method"] == "Real-Split"]
    print("Table 1 (mean over splits)")
    print(f"{'':12s}" + "".join(f"{lab:>16s}" for _, lab, _, _ in UNITS))
    print(f"{'Real-Split':12s}" + "".join(f"{value(rs, k, s):16.{p}f}" for k, _, s, p in UNITS))
    per_seed = {k: [value([r for r in mc if r["train_seed"] == t], k, s) for t in seeds] for k, _, s, _ in UNITS}
    print(f"{'MeCoGen':12s}" + "".join(f"{np.mean(per_seed[k]):.{p}f}+-{np.std(per_seed[k]):.{p}f}".rjust(16) for k, _, _, p in UNITS))
    print("\nTable 7 (per split, MeCoGen)")
    print(f"{'':16s}" + "".join(f"{f'<= day {P.SPLITS[n][0][-1]:g} -> {P.SPLITS[n][1]:g}':>22s}" for n in splits))
    for k, lab, s, p in UNITS:
        cells = []
        for n in splits:
            v = [value([r for r in mc if r["train_seed"] == t and r["split"] == n], k, s) for t in seeds]
            cells.append(f"{np.mean(v):.{p}f}+-{np.std(v):.{p}f}".rjust(22))
        print(f"{lab:16s}" + "".join(cells))
    print(f"({len(seeds)} training seeds x {a.n_gen} generations; W2 = sqrt(2 S), blind to sparsity)")


if __name__ == "__main__":
    main()
