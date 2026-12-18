"""Literature access: PubMed (NCBI E-utilities) search and abstracts, PubMed Central full text.

search_pubmed        PubMed query -> list of {pmid, title, journal, year, first_author, pub_types}
fetch_abstracts      PMIDs -> title, abstract, journal, year, doi, pmcid, publication types
pmid_for_doi         DOI -> PMID ('' if not in PubMed)
fulltext_paragraphs  paragraphs of a PMC full-text article that mention any of the given terms

Full text is available for articles deposited in PubMed Central whose publisher allows XML access;
otherwise `fulltext_paragraphs` says so and only the abstract can be checked.
"""
import json
import re
import xml.etree.ElementTree as ET

from . import _http

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _text(el):
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def search_pubmed(query, max_results=20, sort="relevance"):
    ids = _http.get_json(f"{EUTILS}/esearch.fcgi", _http.ncbi_params(
        {"db": "pubmed", "term": query, "retmax": int(max_results), "retmode": "json", "sort": sort}))
    ids = ids.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    s = _http.get_json(f"{EUTILS}/esummary.fcgi", _http.ncbi_params(
        {"db": "pubmed", "id": ",".join(ids), "retmode": "json"}))["result"]
    out = []
    for pmid in ids:
        r = s.get(pmid, {})
        authors = r.get("authors") or []
        out.append({"pmid": pmid, "title": r.get("title", ""), "journal": r.get("source", ""),
                    "year": (r.get("pubdate") or "")[:4], "first_author": authors[0]["name"] if authors else "",
                    "pub_types": r.get("pubtype", [])})
    return out


def fetch_abstracts(pmids):
    """Abstract records for up to ~200 PMIDs; PMIDs PubMed does not return are listed under 'missing'."""
    pmids = [str(p).strip() for p in pmids if str(p).strip()]
    if not pmids:
        return {"records": [], "missing": []}
    root = ET.fromstring(_http.get(f"{EUTILS}/efetch.fcgi", _http.ncbi_params(
        {"db": "pubmed", "id": ",".join(pmids), "rettype": "abstract", "retmode": "xml"})))
    recs = []
    for art in root.findall("PubmedArticle"):
        mc = art.find("MedlineCitation")
        a = mc.find("Article")
        parts = []
        for t in a.findall("Abstract/AbstractText"):
            label = t.get("Label")
            parts.append(f"{label}: {_text(t)}" if label else _text(t))
        ids = {i.get("IdType"): (i.text or "").strip() for i in art.findall("PubmedData/ArticleIdList/ArticleId")}
        authors = a.findall("AuthorList/Author")
        first = f"{_text(authors[0].find('LastName'))} {_text(authors[0].find('Initials'))}".strip() if authors else ""
        year = _text(a.find("Journal/JournalIssue/PubDate/Year")) or _text(a.find("Journal/JournalIssue/PubDate/MedlineDate"))[:4]
        recs.append({"pmid": _text(mc.find("PMID")), "title": _text(a.find("ArticleTitle")),
                     "journal": _text(a.find("Journal/Title")), "year": year, "first_author": first,
                     "doi": ids.get("doi", ""), "pmcid": ids.get("pmc", ""),
                     "pub_types": [_text(p) for p in a.findall("PublicationTypeList/PublicationType")],
                     "abstract": "\n".join(parts)})
    got = {r["pmid"] for r in recs}
    return {"records": recs, "missing": [p for p in pmids if p not in got]}


def pmid_for_doi(doi):
    r = _http.get_json(f"{EUTILS}/esearch.fcgi", _http.ncbi_params(
        {"db": "pubmed", "term": f"{doi}[doi]", "retmode": "json"}))
    ids = r.get("esearchresult", {}).get("idlist", [])
    return ids[0] if len(ids) == 1 else ""


def _pmc_paragraphs(pmcid):
    """[(section title, paragraph text)] of a PMC article body and figure/table captions, or None."""
    xml = _http.get(f"{EUTILS}/efetch.fcgi", _http.ncbi_params({"db": "pmc", "id": pmcid.removeprefix("PMC")}))
    root = ET.fromstring(xml)
    body = root.find(".//article/body")
    if body is None:
        return None
    out = []

    def walk(el, title):
        for ch in el:
            if ch.tag == "sec":
                walk(ch, _text(ch.find("title")) or title)
            elif ch.tag == "p":
                out.append((title, _text(ch)))
            elif ch.tag in ("fig", "table-wrap"):
                cap = _text(ch.find("caption"))
                if cap:
                    out.append((f"{title} [{ch.tag} caption]", cap))
            else:
                walk(ch, title)

    walk(body, "")
    return out


def fulltext_paragraphs(pmid, terms, offset=0, max_chars=12000):
    """Paragraphs of the PMC full text of `pmid` mentioning any of `terms` (case-insensitive whole words).

    Returns {available, pmcid, n_paragraphs, n_matching, shown: [first, last], paragraphs: [{section, text}],
    note}. Matching paragraphs are returned in order from `offset` until `max_chars` is reached; the note
    states how many were left out, so nothing is dropped silently.
    """
    rec = fetch_abstracts([pmid])["records"]
    if not rec:
        return {"available": False, "pmcid": "", "note": f"PMID {pmid} not found in PubMed"}
    pmcid = rec[0]["pmcid"]
    if not pmcid:
        return {"available": False, "pmcid": "", "note": "not in PubMed Central; only the abstract is available"}
    paras = _pmc_paragraphs(pmcid)
    if not paras:
        return {"available": False, "pmcid": pmcid,
                "note": "PubMed Central does not provide the full-text XML of this article; only the abstract is available"}
    pats = [re.compile(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])", re.I) for t in terms if str(t).strip()]
    hits = [(s, p) for s, p in paras if any(q.search(p) for q in pats)] if pats else paras
    shown, size = [], 0
    for s, p in hits[offset:]:
        if shown and size + len(p) > max_chars:
            break
        shown.append({"section": s, "text": p})
        size += len(p)
    last = offset + len(shown)
    note = (f"showing matching paragraphs {offset + 1}-{last} of {len(hits)}"
            + (f"; call again with offset={last} for the rest" if last < len(hits) else "")) if hits else \
        "no paragraph mentions the given terms"
    return {"available": True, "pmcid": pmcid, "n_paragraphs": len(paras), "n_matching": len(hits),
            "shown": [offset + 1, last], "paragraphs": shown, "note": note}


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False)
