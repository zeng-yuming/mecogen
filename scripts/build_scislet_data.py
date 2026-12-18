"""Build data/scislet_core.npz from the GSE114412 (Veres et al. 2019) Stage-5 files.

Inputs (in --src): GSE114412_Stage_5.all.processed_counts.tsv.gz and
GSE114412_Stage_5.all.cell_metadata.tsv.gz.
Output: processed counts of the 45 core genes (float32, as in the source matrix), day, and the
model state of every cell (the 12 published clusters merged into 7 states).
"""
import argparse
import os

import numpy as np
import pandas as pd

GENES = ["SOX9", "PDX1", "NKX6-1", "PTF1A", "SOX2", "ONECUT1", "HNF1B",
         "HES1", "NEUROG3", "NEUROD1", "INSM1", "DLL1",
         "CHGA", "CHGB", "NKX2-2", "PAX4", "ARX", "ISL1", "RFX6", "PAX6",
         "INS", "IAPP", "MAFA", "MAFB", "SLC30A8", "G6PC2", "PCSK1",
         "GCG", "IRX2", "TTR",
         "LMX1A", "TPH1", "SLC18A1", "FEV", "DDC", "CDX2",
         "SST", "HHEX",
         "KRT19", "CPA1", "ID1", "VIM",
         "PHOX2A", "PHOX2B",
         "MKI67"]
STATES = ["Prog", "EndoProg", "EndoPrec", "SCbeta", "SCec", "SCalpha", "SSTHhex"]
MERGE = {
    "prog_nkx61": "Prog", "prog_sox2": "Prog", "exo": "Prog",
    "neurog3_early": "EndoProg", "neurog3_mid": "EndoProg",
    "neurog3_late": "EndoPrec", "fev_high_isl_low": "EndoPrec", "phox2a": "EndoPrec",
    "sc_beta": "SCbeta", "sc_ec": "SCec", "sc_alpha": "SCalpha", "sst_hhex": "SSTHhex",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bc = "# library.barcode"
    expr = pd.read_csv(os.path.join(a.src, "GSE114412_Stage_5.all.processed_counts.tsv.gz"), sep="\t",
                       usecols=[bc] + GENES, index_col=0, dtype={g: np.float32 for g in GENES})[GENES]
    meta = pd.read_csv(os.path.join(a.src, "GSE114412_Stage_5.all.cell_metadata.tsv.gz"), sep="\t")
    meta = meta.set_index("library.barcode").reindex(expr.index)
    assert meta["Assigned_cluster"].notna().all()
    day = expr.index.str.extract(r"_S5d(\d+)_")[0].astype(int).to_numpy()
    state = meta["Assigned_cluster"].map(lambda c: STATES.index(MERGE[c])).to_numpy()
    np.savez_compressed(a.out, genes=np.array(GENES), states=np.array(STATES),
                        expr=expr.to_numpy(np.float32), day=day.astype(np.int16), state=state.astype(np.int8))


if __name__ == "__main__":
    main()
