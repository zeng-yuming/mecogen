"""Build data/ipsc_expansion_<n>.npz (33 core genes + n downstream genes per cell) from the
processed GSE175634 matrix: core_X / target_Y = log1p(SCTransform counts)."""
import argparse

import numpy as np

DAYS = {"day0": 0, "day1": 1, "day3": 3, "day5": 5, "day7": 7, "day11": 11, "day15": 15}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = np.load(a.src, allow_pickle=True)
    np.savez_compressed(a.out, core_X=d["core_X"].astype(np.float32), target_Y=d["target_Y"].astype(np.float32),
             state=d["state_onehot"].argmax(axis=1).astype(np.int8), day=np.array([DAYS[x] for x in d["day"]], np.int16),
             genes=np.array([str(g) for g in d["hvg_gene_names"]]), core_genes=np.array([str(g) for g in d["core_gene_names"]]),
             states=np.array([str(s) for s in d["states"]]))


if __name__ == "__main__":
    main()
