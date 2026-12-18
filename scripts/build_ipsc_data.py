"""Build data/ipsc_core.npz from the GSE175634 files.

Inputs (in --src): GSE175634_cell_metadata.tsv and cache/grn_genes_wide.csv.gz
(SCTransform-corrected expression of the 33 core genes, one row per cell, 1-based cell index).
"""
import argparse
import os

import numpy as np
import pandas as pd

GENES = ["OCT4", "SOX2", "NANOG", "WNT8A", "CER1", "BMP4", "NODAL", "CTNNB1", "DKK1", "TBXT",
         "EOMES", "MIXL1", "SMAD1", "MESP1", "KDR", "PDGFRA", "HAND1", "HAND2", "ISL1", "NKX2-5",
         "GATA4", "TBX5", "MEF2C", "MYOCD", "TNNT2", "ACTC1", "MYH6", "MYH7", "MYL7", "TPM1",
         "PBX1", "PITX2", "VIM"]
STATES = ["IPSC", "MES", "CMES", "PROG", "CM", "CF"]
DAYS = {"day0": 0, "day1": 1, "day3": 3, "day5": 5, "day7": 7, "day11": 11, "day15": 15}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = pd.read_csv(os.path.join(a.src, "GSE175634_cell_metadata.tsv"), sep="\t").reset_index(drop=True)
    meta.index = meta.index + 1
    expr = pd.read_csv(os.path.join(a.src, "cache", "grn_genes_wide.csv.gz"), index_col=0)
    df = meta.join(expr)
    state = df["type"].map({s: i for i, s in enumerate(STATES)}).fillna(-1).astype(np.int8).to_numpy()
    day = df["diffday"].map(DAYS).fillna(-1).astype(np.int16).to_numpy()
    np.savez_compressed(a.out, genes=np.array(GENES), states=np.array(STATES),
                        expr=df[GENES].to_numpy(np.float64), day=day, state=state,
                        cycling=(df["G2M.Score"] > df["S.Score"]).to_numpy())


if __name__ == "__main__":
    main()
