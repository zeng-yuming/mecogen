"""Build data/mef_expansion_<n>.npz (41 core genes + n downstream genes per cell) from the processed
Waddington-OT matrix (labelled Dox cells before day 8.25, 2i cells from day 8.25 on):
core_X / target_Y = log1p(normalized counts)."""
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = np.load(a.src, allow_pickle=True)
    np.savez_compressed(a.out, core_X=d["core_X"].astype(np.float32), target_Y=d["target_Y"].astype(np.float32),
                        state=d["state_onehot"].argmax(axis=1).astype(np.int8), day=d["day"].astype(np.float64),
                        cond=np.array([str(c) for c in d["cond"]]), genes=np.array([str(g) for g in d["hvg_gene_names"]]),
                        core_genes=np.array([str(g) for g in d["core_gene_names"]]),
                        states=np.array([str(s) for s in d["states"]]))


if __name__ == "__main__":
    main()
