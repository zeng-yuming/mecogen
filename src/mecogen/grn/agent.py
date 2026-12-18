"""Two-stage, AI-assisted literature curation of a signed GRN with Claude.

construct(species, cell_types, context, ...)  construction agent: identifies the core regulatory genes and
                                             records experimentally investigated interactions, one row per
                                             (interaction, supporting paper)
verify(table, ...)                           verification agent: re-reads every cited source and judges
                                             evidence, direction, sign and context, and looks for
                                             conflicting reports

The agents search PubMed, read abstracts and PubMed Central full text, and consult STRING and Gene Ontology
(mecogen.grn.literature, mecogen.grn.kg). Both refuse to record a citation whose abstract or full text was
not retrieved in the same session. The criteria are in prompts/construct.md and prompts/verify.md.

Requires the `anthropic` package (pip install "mecogen[grn]") and Claude API credentials: run
`ant auth login`, or set ANTHROPIC_API_KEY. Each run makes many API calls and is billed to that account.
"""
import json
import sys
from dataclasses import dataclass, field
from importlib import resources
from typing import Literal

import pandas as pd

from . import kg, literature
from .table import EDGE_COLUMNS, VERIFY_COLUMNS

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
EdgeType = Literal["transcriptional", "signaling", "input", "transition_gate", "autoregulation"]
Check = Literal["yes", "no", "unclear"]
Verdict = Literal["supported", "partially_supported", "unsupported", "conflicting", "unverifiable"]


def _prompt(name):
    return resources.files("mecogen.grn").joinpath(f"prompts/{name}.md").read_text(encoding="utf-8")


def _anthropic():
    try:
        import anthropic
    except ImportError as e:
        raise ImportError('the GRN agents need the anthropic package: pip install "mecogen[grn]"') from e
    return anthropic


@dataclass
class Session:
    """What one agent conversation has read; the record tools check citations against it."""
    taxon: int = 9606
    read: dict = field(default_factory=dict)        # pmid -> "abstract" | "fulltext"
    not_in_pubmed: set = field(default_factory=set)  # PMIDs requested but not returned by PubMed
    dois: dict = field(default_factory=dict)        # doi -> pmid ("" if not in PubMed)
    log: list = field(default_factory=list)


@dataclass
class Result:
    table: pd.DataFrame
    summary: str
    core_genes: pd.DataFrame | None = None
    stop_reasons: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)


def _research_tools(session):
    anthropic = _anthropic()
    from anthropic.lib.tools import ToolError
    beta_tool = anthropic.beta_tool

    @beta_tool
    def search_pubmed(query: str, max_results: int = 20) -> str:
        """Search PubMed. Use PubMed query syntax, e.g. 'NEUROG3[tiab] AND NEUROD1[tiab] AND pancreas'.
        Returns PMID, title, journal, year, first author and publication types; read a paper with
        read_abstracts or read_fulltext before citing it.

        Args:
            query: PubMed query.
            max_results: Number of results (at most 50).
        """
        return literature.dumps(literature.search_pubmed(query, min(int(max_results), 50)))

    @beta_tool
    def read_abstracts(pmids: list[str]) -> str:
        """Read the title, abstract, journal, year, DOI and PMC id of up to 20 PubMed articles.

        Args:
            pmids: PubMed ids.
        """
        if len(pmids) > 20:
            raise ToolError("at most 20 PMIDs per call")
        r = literature.fetch_abstracts(pmids)
        for rec in r["records"]:
            session.read.setdefault(rec["pmid"], "abstract")
        session.not_in_pubmed.update(r["missing"])
        return literature.dumps(r)

    @beta_tool
    def read_fulltext(pmid: str, terms: list[str], offset: int = 0) -> str:
        """Read the paragraphs (and figure captions) of the PubMed Central full text of a paper that mention
        any of the terms. Use both gene symbols and their aliases as terms. Says when no full text is available.

        Args:
            pmid: PubMed id.
            terms: Words to look for (case-insensitive whole words), e.g. ['NEUROG3', 'NGN3', 'NEUROD1'].
            offset: Index of the first matching paragraph to return, for paging through long results.
        """
        r = literature.fulltext_paragraphs(pmid, terms, offset=offset)
        if r.get("available"):
            session.read[str(pmid)] = "fulltext"
        return literature.dumps(r)

    @beta_tool
    def find_pmid_for_doi(doi: str) -> str:
        """Find the PubMed id of a DOI ('' if the article is not in PubMed).

        Args:
            doi: The DOI, e.g. 10.1038/s41586-019-1168-5.
        """
        pmid = literature.pmid_for_doi(doi)
        session.dois[doi.strip().lower()] = pmid
        return literature.dumps({"doi": doi, "pmid": pmid})

    @beta_tool
    def string_regulatory_edges(genes: list[str], min_score: float = 0.4) -> str:
        """Candidate directed, signed regulator->target edges among the genes from the STRING regulatory
        network (curated databases and text mining). Candidates only: confirm each in the literature.

        Args:
            genes: Gene symbols of the study species.
            min_score: Minimum STRING combined score (0-1).
        """
        return kg.string_regulatory(genes, session.taxon, min_score=min_score).to_json(orient="records")

    @beta_tool
    def go_tf_annotations(genes: list[str]) -> str:
        """Which genes carry a Gene Ontology 'DNA-binding transcription factor activity' annotation.

        Args:
            genes: Gene symbols of the study species.
        """
        tf, missing = kg.tf_flags(genes, session.taxon)
        return literature.dumps({"transcription_factor": tf, "not_found_in_uniprot": missing})

    return [search_pubmed, read_abstracts, read_fulltext, find_pmid_for_doi, string_regulatory_edges,
            go_tf_annotations], ToolError


def _params(model, effort, fallbacks):
    p = {"model": model, "max_tokens": 16000, "thinking": {"type": "adaptive"},
         "output_config": {"effort": effort}, "cache_control": {"type": "ephemeral"}}
    if fallbacks is not None:
        p.update(betas=[FALLBACK_BETA], fallbacks=fallbacks)
    return p


def _run(client, params, tools, system, user, output_format, max_iterations, verbose, usage, label):
    """Drive one agent conversation to the end; returns (parsed output or None, stop_reason)."""
    runner = client.beta.messages.tool_runner(tools=tools, system=system, max_iterations=max_iterations,
                                              output_format=output_format,
                                              messages=[{"role": "user", "content": user}], **params)
    stop = None
    for msg in runner:
        u = msg.usage
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            usage[k] = usage.get(k, 0) + (getattr(u, k, 0) or 0)
        stop = msg.stop_reason
        if verbose:
            calls = [f"{b.name}({json.dumps(b.input, ensure_ascii=False)[:120]})" for b in msg.content
                     if b.type == "tool_use"]
            print(f"[{label}] {stop}: " + ("; ".join(calls) if calls else "final answer"), file=sys.stderr, flush=True)
        if stop in ("refusal", "max_tokens"):
            runner.close()
            print(f"[{label}] stopped early: stop_reason={stop}; the rows recorded so far are kept",
                  file=sys.stderr, flush=True)
            return None, stop
    final = runner.until_done()
    if final.stop_reason == "tool_use":
        print(f"[{label}] max_iterations={max_iterations} reached before the agent finished; the rows recorded "
              "so far are kept", file=sys.stderr, flush=True)
        return None, "max_iterations"
    return final.parsed_output, final.stop_reason


def construct(species, cell_types, context, genes=None, inputs=None, max_genes=30, model=DEFAULT_MODEL,
              effort="high", max_iterations=300, fallbacks="default", client=None, verbose=True):
    """Construction agent. Returns Result(table=edge table, core_genes, summary, stop_reasons, usage).

    species     e.g. "human", "mouse" or an NCBI taxon id
    cell_types  the cell states of the system, e.g. "iPSC, mesoderm, cardiac progenitor, cardiomyocyte"
    context     developmental context / protocol, e.g. "small-molecule WNT-modulation cardiac differentiation"
    genes       optional seed genes the network must consider
    inputs      optional external inputs of the protocol (small molecules, induced transgenes)
    """
    anthropic = _anthropic()
    from pydantic import BaseModel
    beta_tool = anthropic.beta_tool

    class CoreGene(BaseModel):
        symbol: str
        role: str

    class ConstructionSummary(BaseModel):
        core_genes: list[CoreGene]
        summary: str

    session = Session(taxon=kg.taxon(species))
    rows = []
    tools, ToolError = _research_tools(session)

    @beta_tool(strict=True)
    def record_edge(regulator: str, target: str, sign: Literal["+", "-"], edge_type: EdgeType, finding: str,
                    assay: str, context: str, pmid: str, doi: str, reference: str) -> str:
        """Record one regulatory interaction with one supporting paper. Call once per (interaction, paper).
        The paper must have been read in this session with read_abstracts or read_fulltext.

        Args:
            regulator: Official gene symbol of the regulator, or the name of an external input.
            target: Official gene symbol of the target, or 'FROM->TO' for a transition gate.
            sign: '+' activation, '-' repression.
            edge_type: transcriptional, signaling, input, transition_gate or autoregulation.
            finding: What the experiment showed, in one or two sentences.
            assay: Experimental method, e.g. knockout, knockdown, overexpression, ChIP-seq, reporter assay.
            context: Species, cell type or tissue, and stage of the experiment.
            pmid: PubMed id of the supporting paper.
            doi: DOI of the supporting paper ('' if unknown).
            reference: 'FirstAuthor Year Journal'.
        """
        pmid = pmid.strip()
        if not pmid.isdigit():
            raise ToolError("pmid must be a PubMed id (digits); find it with search_pubmed or find_pmid_for_doi")
        if pmid not in session.read:
            raise ToolError(f"PMID {pmid} has not been read in this session; read it with read_abstracts or "
                            "read_fulltext first")
        if not finding.strip():
            raise ToolError("finding is empty")
        row = dict(regulator=regulator.strip(), target=target.strip(), sign=sign, edge_type=edge_type,
                   finding=finding.strip(), assay=assay.strip(), context=context.strip(), pmid=pmid,
                   doi=doi.strip(), reference=reference.strip())
        if any(all(r[k] == row[k] for k in ("regulator", "target", "sign", "pmid")) for r in rows):
            return f"already recorded: {row['regulator']} -> {row['target']} ({sign}) PMID {pmid}"
        rows.append(row)
        return f"recorded row {len(rows)}: {row['regulator']} -> {row['target']} ({sign}) PMID {pmid}"

    user = [f"Species: {species}", f"Cell types / states: {cell_types}", f"Developmental context: {context}",
            f"Keep the network to at most {max_genes} genes plus external inputs."]
    if genes:
        user.append("Seed genes to consider: " + (genes if isinstance(genes, str) else ", ".join(genes)))
    if inputs:
        user.append("External inputs of the protocol: " + (inputs if isinstance(inputs, str) else ", ".join(inputs)))
    client = client or anthropic.Anthropic()
    usage = {}
    out, stop = _run(client, _params(model, effort, fallbacks), [*tools, record_edge], _prompt("construct"),
                     "\n".join(user), ConstructionSummary, max_iterations, verbose, usage, "construct")
    table = pd.DataFrame(rows, columns=EDGE_COLUMNS)
    core = pd.DataFrame([g.model_dump() for g in out.core_genes], columns=["symbol", "role"]) if out else None
    return Result(table=table, summary=out.summary if out else "", core_genes=core, stop_reasons=[stop],
                  usage=usage)


def verify(table, species="human", batch_size=8, model=DEFAULT_MODEL, effort="high", max_iterations=150,
           fallbacks="default", client=None, verbose=True):
    """Verification agent. Returns Result(table=input rows + verification columns, summary, ...).

    Rows are checked in batches of `batch_size` (rows of the same edge kept together), each batch in a fresh
    conversation. A row the agent did not reach gets verdict 'not_checked'.
    """
    anthropic = _anthropic()
    from pydantic import BaseModel
    beta_tool = anthropic.beta_tool

    class VerificationSummary(BaseModel):
        summary: str

    t = table.reset_index(drop=True).copy()
    for c in VERIFY_COLUMNS:
        t[c] = ""
    order = t.sort_values(["regulator", "target", "sign"], kind="stable").index.tolist()
    client = client or anthropic.Anthropic()
    usage, stops, summaries = {}, [], []
    for b in range(0, len(order), batch_size):
        ids = order[b:b + batch_size]
        session = Session(taxon=kg.taxon(species))
        tools, ToolError = _research_tools(session)

        def _cited_pmid(i):
            pmid, doi = str(t.at[i, "pmid"]).strip(), str(t.at[i, "doi"]).strip().lower()
            if pmid:
                return pmid
            if doi and doi not in session.dois:
                raise ToolError(f"row {i} cites only DOI {doi}; resolve it with find_pmid_for_doi first")
            return session.dois.get(doi, "")

        @beta_tool(strict=True)
        def record_verdict(row_id: int, verdict: Verdict, direction_ok: Check, sign_ok: Check, context_ok: Check,
                           checked_sources: str, issues: str, conflicting_refs: list[str]) -> str:
            """Record the verdict for one row, once per row. The row's cited paper must have been read in this
            session, and so must every paper listed in conflicting_refs.

            Args:
                row_id: The row id given in the request.
                verdict: supported, partially_supported, unsupported, conflicting or unverifiable.
                direction_ok: Whether the paper shows regulator -> target (yes, no, unclear).
                sign_ok: Whether the paper shows the claimed sign (yes, no, unclear).
                context_ok: Whether the experiment's context matches the row's context (yes, no, unclear).
                checked_sources: What you read, e.g. 'PMID:12345 abstract+fulltext'.
                issues: Problems found ('' if none).
                conflicting_refs: PMIDs of papers you read that report the opposite sign or direction.
            """
            if row_id not in ids:
                raise ToolError(f"row_id {row_id} is not one of the rows of this request: {ids}")
            pmid = _cited_pmid(row_id)
            if pmid and pmid not in session.read and pmid not in session.not_in_pubmed:
                raise ToolError(f"the cited PMID {pmid} of row {row_id} has not been read in this session; read "
                                "it with read_abstracts or read_fulltext first")
            unread = [p for p in conflicting_refs if p.strip() not in session.read]
            if unread:
                raise ToolError(f"conflicting_refs not read in this session: {unread}")
            t.loc[row_id, VERIFY_COLUMNS] = [verdict, direction_ok, sign_ok, context_ok, checked_sources.strip(),
                                             issues.strip(), ";".join(p.strip() for p in conflicting_refs)]
            return f"recorded verdict for row {row_id}: {verdict}"

        rows = [{"row_id": i, **{c: t.at[i, c] for c in EDGE_COLUMNS}} for i in ids]
        user = (f"Species of the network: {species}. Verify each of these {len(rows)} rows and record a verdict "
                f"for every row id:\n{json.dumps(rows, ensure_ascii=False, indent=1)}")
        out, stop = _run(client, _params(model, effort, fallbacks), [*tools, record_verdict], _prompt("verify"),
                         user, VerificationSummary, max_iterations, verbose, usage, f"verify {b // batch_size + 1}")
        stops.append(stop)
        if out:
            summaries.append(out.summary)
    t.loc[t["verdict"] == "", "verdict"] = "not_checked"
    return Result(table=t, summary="\n\n".join(summaries), stop_reasons=stops, usage=usage)
