"""SC-islet forecasts at days 6 and 7 from training days 0-5 (Table 1), mean +- SD over training seeds.

python scripts/reproduce_scislet.py                    # paper Stage-1 parameters, checkpoints/scislet_2000_main_s<seed>.pt
python scripts/reproduce_scislet.py --train            # train generators whose checkpoint is missing (30k + 20k steps each)
python scripts/reproduce_scislet.py --stage1 fit       # re-fit Stage 1 on the training days
"""
import argparse
import json
import os

import numpy as np
import torch

from mecogen.datasets.scislet import SCisletCore, SCisletExpansion
from mecogen.paper import fitted_stage1, scislet as P
from mecogen.stage1 import scislet as S1
from mecogen.stage2 import Generator

UNITS = [("mmd", "MMD x1e3", 1e3, 4), ("energy", "Energy x1e3", 1e3, 3), ("mean_KS", "KS", 1, 3), ("zero_frac_err", "zero err", 1, 3),
         ("W2", "W2", 1, 2)]


def value(rows, key, scale):
    v = [np.sqrt(2 * max(r["W2"], 0.0)) if key == "W2" else r[key] * scale for r in rows]   # W2 reported as sqrt(2 S)
    return float(np.mean(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", default="paper", help="'paper' (fitted parameters used in the paper), 'fit', or a json file")
    ap.add_argument("--train-seeds", default=",".join(map(str, P.TRAIN_SEEDS)))
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--train", action="store_true", help="train generators whose checkpoint is missing")
    ap.add_argument("--n-gen", type=int, default=P.N_GEN_SEEDS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="scislet_table1.json")
    a = ap.parse_args()

    core = SCisletCore()
    if a.stage1 == "paper":
        s1 = S1.load(fitted_stage1("scislet", "main"), data=core)
    elif a.stage1 == "fit":
        s1 = S1.fit(P.TRAIN_DAYS, data=core)
        json.dump(s1.params(), open(a.out.replace(".json", "_stage1.json"), "w"), indent=1)
    else:
        s1 = S1.load(json.load(open(a.stage1)), data=core)
    pred = {d: s1.predict(d) for d in P.TEST_DAYS}
    exp = SCisletExpansion(2000, core=core)

    rows, seeds = [], [int(s) for s in a.train_seeds.split(",")]
    for seed in seeds:
        path = os.path.join(a.checkpoints, f"scislet_2000_main_s{seed}.pt")
        if os.path.exists(path):
            gen = Generator.load(path, device=a.device)
        elif a.train:
            c, z, Y = exp.cells(P.TRAIN_DAYS)
            gen = Generator.fit(z, c, Y, n_states=len(exp.states), core_raw=exp.to_raw(c), device=a.device, **P.stage2_recipe(seed))
            gen.save(path)
        else:
            raise SystemExit(f"{path} not found (use --train)")
        for d in P.TEST_DAYS:
            R_all, _ = P.real_panel(exp, d)
            X, Z = pred[d]
            for g in range(a.n_gen):
                rows.append({"method": "MeCoGen", "train_seed": seed, "day": d, "gen": g,
                             **P.score(R_all, P.generate(X, Z, gen, exp, g), device=a.device)})
    for d in P.TEST_DAYS:
        R_all, _ = P.real_panel(exp, d)
        rows.append({"method": "Real-Split", "day": d, **P.score(*P.real_split(R_all), device=a.device)})
    json.dump(rows, open(a.out, "w"), indent=1)

    mc, rs = [r for r in rows if r["method"] == "MeCoGen"], [r for r in rows if r["method"] == "Real-Split"]
    print(f"{'':12s}" + "".join(f"{lab:>16s}" for _, lab, _, _ in UNITS))
    print(f"{'Real-Split':12s}" + "".join(f"{value(rs, k, s):16.{p}f}" for k, _, s, p in UNITS))
    per_seed = {k: [value([r for r in mc if r["train_seed"] == t], k, s) for t in seeds] for k, _, s, _ in UNITS}
    print(f"{'MeCoGen':12s}" + "".join(f"{np.mean(per_seed[k]):.{p}f}+-{np.std(per_seed[k]):.{p}f}".rjust(16) for k, _, _, p in UNITS))
    print(f"({len(seeds)} training seeds x {a.n_gen} generations x days {P.TEST_DAYS}; MMD / energy divided by the panel width; "
          "W2 = sqrt(2 S), blind to sparsity)")


if __name__ == "__main__":
    main()
