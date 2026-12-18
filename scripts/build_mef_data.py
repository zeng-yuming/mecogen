"""Build data/mef_core.npz from the Waddington-OT MEF reprogramming files (Schiebinger et al. 2019).

Inputs (in --src): ExprMatrix.h5ad, cell_days.txt, cell_sets.gmt, gene_set_scores.csv.
Every cell of ExprMatrix.h5ad is kept, in file order; cells without a day annotation get
day = NaN and cond = -1.
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd

GENES = ["Pou5f1", "Sox2", "Klf4", "Myc", "Rcan1", "Taf1c", "Tead4", "Tfap4", "Cbfa2t3", "Gli2",
         "Irf6", "Ovol1", "Nanog", "Snai1", "Snai2", "Zeb1", "Zeb2", "Twist1", "Cdh1", "Epcam",
         "Esrrb", "Sall4", "Tfcp2l1", "Stat3", "Cdx2", "Gata3", "Elf5", "Dmrtc2", "Zic3", "Pou3f1",
         "Id3", "Nfix", "Nfic", "Prrx1", "Pax6", "Sox1", "Nes", "Col1a1", "Col1a2", "Thy1", "Pdgfra"]
STATES = ["Stromal", "MET", "IPS", "Trophoblast", "Neural", "Epithelial"]
CONDS = ["Dox", "serum", "2i"]
# cell_sets.gmt sub-types folded into their coarse parent state
FINE_TO_STATE = {
    "IPS": "IPS", "Stromal": "Stromal", "Neural": "Neural", "MET": "MET",
    "Epithelial": "Epithelial", "Trophoblast": "Trophoblast",
    "OPC": "Neural", "Astrocyte": "Neural", "Neuron": "Neural", "RadialGlia": "Neural",
    "SpongioTropho": "Trophoblast", "ProgenitorTropho": "Trophoblast",
    "SpiralArteryTrophoGiant": "Trophoblast",
}
# a cell carrying more than one coarse label takes the first in this order
STATE_PRIORITY = ["IPS", "Trophoblast", "Neural", "Epithelial", "MET", "Stromal"]


def _str(a):
    return np.array([x.decode() if isinstance(x, bytes) else x for x in a])


def read_expression(path):
    """The GENES columns of the CSR matrix in ExprMatrix.h5ad, read in row chunks."""
    f = h5py.File(path, "r")
    names = _str(f["var"][:]["index"])
    cells = _str(f["obs"][:]["index"])
    name2col = {n: i for i, n in enumerate(names)}
    col_lookup = np.full(len(names), -1, dtype=np.int32)
    col_lookup[np.array([name2col[g] for g in GENES])] = np.arange(len(GENES))
    indptr = f["X/indptr"][:]
    n_cells = len(indptr) - 1
    out = np.zeros((n_cells, len(GENES)), dtype=np.float32)
    data_ds, ind_ds = f["X/data"], f["X/indices"]
    for start in range(0, n_cells, 4000):
        end = min(start + 4000, n_cells)
        lo, hi = int(indptr[start]), int(indptr[end])
        d, ix = data_ds[lo:hi], ind_ds[lo:hi]
        tgt = col_lookup[ix]
        keep = tgt >= 0
        if keep.any():
            rows = np.repeat(np.arange(start, end), np.diff(indptr[start:end + 1]))
            out[rows[keep], tgt[keep]] = d[keep]
    return out, cells


def read_meta(src):
    days = pd.read_csv(os.path.join(src, "cell_days.txt"), sep="\t")
    days["cond"] = days["id"].str.split("_").str[1]
    lab = {}
    with open(os.path.join(src, "cell_sets.gmt")) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            st = FINE_TO_STATE[parts[0]]
            for c in parts[2:]:
                if c not in lab or STATE_PRIORITY.index(st) < STATE_PRIORITY.index(lab[c]):
                    lab[c] = st
    days["state"] = days["id"].map(lab)
    cc = pd.read_csv(os.path.join(src, "gene_set_scores.csv"), usecols=["id", "Cell.cycle"])
    days = days.merge(cc, on="id", how="left")
    days["cycling"] = days["Cell.cycle"] > 0
    return days.set_index("id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    expr, cells = read_expression(os.path.join(a.src, "ExprMatrix.h5ad"))
    meta = read_meta(a.src).reindex(cells)
    np.savez_compressed(
        a.out, genes=np.array(GENES), states=np.array(STATES), conds=np.array(CONDS), expr=expr,
        day=meta["day"].to_numpy(np.float64),
        cond=meta["cond"].map({c: i for i, c in enumerate(CONDS)}).fillna(-1).astype(np.int8).to_numpy(),
        state=meta["state"].map({s: i for i, s in enumerate(STATES)}).fillna(-1).astype(np.int8).to_numpy(),
        cycling=meta["cycling"].fillna(False).astype(bool).to_numpy())


if __name__ == "__main__":
    main()
