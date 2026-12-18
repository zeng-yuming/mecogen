"""The GRN edge table: one row per (edge, supporting reference).

Edge columns
  regulator, target  gene symbols (target may also be a state transition 'FROM->TO' for a gate edge)
  sign               '+' activation, '-' repression
  edge_type          transcriptional | signaling | input | transition_gate | autoregulation
  finding            the experimental finding that supports the edge, in one or two sentences
  assay              e.g. ChIP-seq, knockout, knockdown, overexpression, reporter assay, lineage tracing
  context            species / cell type / developmental stage of the experiment
  pmid, doi          identifiers of the supporting paper
  reference          short citation (first author, year, journal)
Verification columns (filled by mecogen.grn.agent.verify)
  verdict            supported | partially_supported | unsupported | conflicting | unverifiable | not_checked
  direction_ok, sign_ok, context_ok   yes | no | unclear
  checked_sources    what the verifier read (e.g. 'PMID:123 fulltext')
  issues             problems found
  conflicting_refs   PMIDs of papers reporting the opposite direction or sign
"""
import pandas as pd

EDGE_COLUMNS = ["regulator", "target", "sign", "edge_type", "finding", "assay", "context", "pmid", "doi",
                "reference"]
VERIFY_COLUMNS = ["verdict", "direction_ok", "sign_ok", "context_ok", "checked_sources", "issues",
                  "conflicting_refs"]
SIGNS = ("+", "-")
EDGE_TYPES = ("transcriptional", "signaling", "input", "transition_gate", "autoregulation")
VERDICTS = ("supported", "partially_supported", "unsupported", "conflicting", "unverifiable", "not_checked")
CHECKS = ("yes", "no", "unclear")


def new_table(n=0):
    return pd.DataFrame({c: [""] * n for c in EDGE_COLUMNS})


def read_edges(path):
    """Read an edge table (.csv or .json records); missing optional columns are added empty."""
    df = pd.read_json(path, orient="records", dtype=str) if str(path).endswith(".json") else \
        pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in EDGE_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    return df.fillna("")


def write_edges(df, path):
    if str(path).endswith(".json"):
        df.to_json(path, orient="records", indent=1, force_ascii=False)
    else:
        df.to_csv(path, index=False)


def validate_edges(df, require_reference=True):
    """List of problems (empty if none): missing columns, bad sign/edge_type/verdict values, rows without a
    finding or without a PMID/DOI."""
    problems = [f"missing column {c}" for c in EDGE_COLUMNS if c not in df.columns]
    if problems:
        return problems
    for i, r in df.iterrows():
        if not r["regulator"] or not r["target"]:
            problems.append(f"row {i}: empty regulator/target")
        if r["sign"] not in SIGNS:
            problems.append(f"row {i}: sign {r['sign']!r} not in {SIGNS}")
        if r["edge_type"] and r["edge_type"] not in EDGE_TYPES:
            problems.append(f"row {i}: edge_type {r['edge_type']!r} not in {EDGE_TYPES}")
        if require_reference and not (str(r["pmid"]).strip() or str(r["doi"]).strip()):
            problems.append(f"row {i}: no PMID or DOI")
        if require_reference and not str(r["finding"]).strip():
            problems.append(f"row {i}: no finding")
        if "verdict" in df.columns and r["verdict"] and r["verdict"] not in VERDICTS:
            problems.append(f"row {i}: verdict {r['verdict']!r} not in {VERDICTS}")
    return problems


def edges(df):
    """Unique (regulator, target, sign, edge_type) edges of a table."""
    return df[["regulator", "target", "sign", "edge_type"]].drop_duplicates().reset_index(drop=True)
