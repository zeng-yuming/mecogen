"""Build data/scislet_expansion_<n>.npz (n downstream genes per cell, log1p of the processed counts) from the
Stage-5 target-gene matrix; cells in the same order as data/scislet_core.npz."""
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = np.load(a.src, allow_pickle=True)
    np.savez_compressed(a.out, target_Y=d["Y"].astype(np.float32), genes=np.array([str(g) for g in d["genes"]]),
                        day=d["day"].astype(np.int16), state=d["state"].astype(np.int8))


if __name__ == "__main__":
    main()
