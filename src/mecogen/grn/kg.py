"""Knowledge-graph priors: STRING (regulatory and functional networks) and Gene Ontology annotations.

string_regulatory  directed, signed regulator -> target edges from STRING's regulatory network
string_functional  undirected functional associations with STRING's per-channel scores
go_annotations     GO annotations (QuickGO) for gene symbols, mapped through UniProtKB
tf_flags           whether each gene carries a DNA-binding transcription factor activity annotation
prior_network      STRING regulatory edges among the genes, as an edge table of candidates

Knowledge-graph edges are candidates: STRING's regulatory edges come from curated databases and text
mining, so a candidate still needs experimental support before it enters a GRN (see mecogen.grn.agent).
"""
import pandas as pd

from . import _http
from .table import new_table

STRING_API = "https://string-db.org/api/json"
QUICKGO_API = "https://www.ebi.ac.uk/QuickGO/services"
UNIPROT_API = "https://rest.uniprot.org/uniprotkb/search"
TAXA = {"human": 9606, "homo sapiens": 9606, "mouse": 10090, "mus musculus": 10090, "rat": 10116,
        "rattus norvegicus": 10116, "zebrafish": 7955, "danio rerio": 7955}
GO_TF_ACTIVITY = "GO:0003700"  # DNA-binding transcription factor activity (descendants included)


def taxon(species):
    """NCBI taxon id for a species name or id."""
    if isinstance(species, int) or str(species).isdigit():
        return int(species)
    t = TAXA.get(str(species).strip().lower())
    if t is None:
        raise ValueError(f"unknown species {species!r}; pass the NCBI taxon id (e.g. 9606 human, 10090 mouse)")
    return t


def _genes(genes):
    genes = [g.strip() for g in (genes.split(",") if isinstance(genes, str) else genes) if g.strip()]
    if not genes:
        raise ValueError("no genes given")
    return genes


def string_ids(genes, species):
    """Map gene symbols to STRING identifiers. Returns (DataFrame[query, string_id, preferred_name], unmapped)."""
    genes = _genes(genes)
    rows = _http.get_json(f"{STRING_API}/get_string_ids", {
        "identifiers": "\r".join(genes), "species": taxon(species), "limit": 1, "echo_query": 1,
        "caller_identity": "mecogen"})
    df = pd.DataFrame([{"query": r["queryItem"], "string_id": r["stringId"], "preferred_name": r["preferredName"]}
                       for r in rows], columns=["query", "string_id", "preferred_name"])
    return df, [g for g in genes if g not in set(df["query"])]


def string_regulatory(genes, species, min_score=0.4, add_nodes=0):
    """Directed, signed edges among `genes` from STRING's regulatory network.

    Returns a DataFrame [regulator, target, sign, combined_score, experimental_score, database_score,
    textmining_score]; sign is '+', '-' or '' when STRING gives no sign. `add_nodes` > 0 lets STRING add
    that many extra interactors.
    """
    rows = _http.get_json(f"{STRING_API}/network", {
        "identifiers": "\r".join(_genes(genes)), "species": taxon(species), "network_type": "regulatory",
        "required_score": int(round(min_score * 1000)), "add_nodes": add_nodes, "caller_identity": "mecogen"})
    sign = {"pos": "+", "neg": "-"}
    out = [{"regulator": r["source_preferred_name"], "target": r["target_preferred_name"],
            "sign": sign.get(r.get("sign") or "", ""), "combined_score": r.get("combined_score"),
            "experimental_score": r.get("experimental_score"), "database_score": r.get("database_score"),
            "textmining_score": r.get("textmining_score")} for r in rows]
    cols = ["regulator", "target", "sign", "combined_score", "experimental_score", "database_score",
            "textmining_score"]
    return pd.DataFrame(out, columns=cols).drop_duplicates().reset_index(drop=True)


def string_functional(genes, species, min_score=0.4, network_type="functional"):
    """Undirected STRING associations among `genes` (network_type 'functional' or 'physical')."""
    rows = _http.get_json(f"{STRING_API}/network", {
        "identifiers": "\r".join(_genes(genes)), "species": taxon(species), "network_type": network_type,
        "required_score": int(round(min_score * 1000)), "caller_identity": "mecogen"})
    chan = {"score": "combined_score", "escore": "experimental", "dscore": "database", "tscore": "textmining",
            "ascore": "coexpression", "nscore": "neighborhood", "fscore": "fusion", "pscore": "cooccurrence"}
    out = [{"gene_a": r["preferredName_A"], "gene_b": r["preferredName_B"], **{v: r.get(k) for k, v in chan.items()}}
           for r in rows]
    return pd.DataFrame(out, columns=["gene_a", "gene_b", *chan.values()]).drop_duplicates().reset_index(drop=True)


def uniprot_accessions(genes, species):
    """Reviewed UniProtKB accession per gene symbol. Returns (dict symbol -> accession, unmapped)."""
    acc, missing = {}, []
    for g in _genes(genes):
        tsv = _http.get(UNIPROT_API, {"query": f"gene_exact:{g} AND organism_id:{taxon(species)} AND reviewed:true",
                                      "fields": "accession", "format": "tsv", "size": 1})
        lines = tsv.strip().splitlines()
        if len(lines) > 1:
            acc[g] = lines[1].split("\t")[0]
        else:
            missing.append(g)
    return acc, missing


def go_annotations(genes, species, go_id=None, aspect=None, page_size=200):
    """GO annotations for `genes` from QuickGO.

    `go_id` restricts to that term and its descendants (e.g. GO:0003700 for transcription factor activity);
    `aspect` is 'molecular_function', 'biological_process' or 'cellular_component'. Returns a DataFrame
    [gene, accession, qualifier, go_id, go_name, aspect, evidence, reference] and the unmapped symbols.
    """
    acc, missing = uniprot_accessions(genes, species)
    sym = {a: g for g, a in acc.items()}
    rows = []
    for a in acc.values():
        params = {"geneProductId": f"UniProtKB:{a}", "taxonId": taxon(species), "limit": page_size,
                  "includeFields": "goName"}
        if go_id:
            params.update(goId=go_id, goUsage="descendants")
        if aspect:
            params["aspect"] = aspect
        page = 1
        while True:
            r = _http.get_json(f"{QUICKGO_API}/annotation/search", dict(params, page=page))
            for x in r.get("results", []):
                rows.append({"gene": sym[a], "accession": a, "qualifier": x.get("qualifier"), "go_id": x["goId"],
                             "go_name": x.get("goName"), "aspect": x.get("goAspect"),
                             "evidence": x.get("goEvidence"), "reference": x.get("reference")})
            pages = r.get("pageInfo", {}).get("total", 1)
            if page >= pages:
                break
            page += 1
    cols = ["gene", "accession", "qualifier", "go_id", "go_name", "aspect", "evidence", "reference"]
    return pd.DataFrame(rows, columns=cols).drop_duplicates().reset_index(drop=True), missing


def tf_flags(genes, species):
    """Per gene: True if annotated (non-NOT) with DNA-binding transcription factor activity (GO:0003700 or a
    descendant). Returns (dict symbol -> bool, unmapped)."""
    ann, missing = go_annotations(genes, species, go_id=GO_TF_ACTIVITY)
    ann = ann[~ann["qualifier"].fillna("").str.startswith("NOT")]
    tf = set(ann["gene"])
    return {g: g in tf for g in _genes(genes) if g not in missing}, missing


def prior_network(genes, species, min_score=0.4):
    """STRING regulatory edges among `genes` as an edge table (candidates; finding/reference left empty).

    The STRING scores are kept in the `context` column; `edge_type` is 'transcriptional' when the regulator
    carries a GO transcription-factor annotation and 'signaling' otherwise.
    """
    reg = string_regulatory(genes, species, min_score=min_score)
    tf, _ = tf_flags(sorted(set(reg["regulator"])), species) if len(reg) else ({}, [])
    t = new_table(len(reg))
    t["regulator"], t["target"], t["sign"] = reg["regulator"].values, reg["target"].values, reg["sign"].values
    t["edge_type"] = ["transcriptional" if tf.get(r) else "signaling" for r in reg["regulator"]]
    t["context"] = [f"STRING regulatory combined={c} experimental={e} database={d} textmining={m}"
                    for c, e, d, m in reg[["combined_score", "experimental_score", "database_score",
                                           "textmining_score"]].itertuples(index=False)]
    t["reference"] = f"STRING v{string_version()} regulatory network"
    return t


def string_version():
    return _http.get_json(f"{STRING_API}/version")[0]["string_version"]
