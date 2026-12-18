"""GRN module tests. Offline by default; MECOGEN_NETWORK_TESTS=1 also queries PubMed, PMC, STRING and QuickGO.

The agent tests replace the Claude API with a mock HTTP transport that replays a scripted conversation, so
they check the request parameters, the tool loop and the citation guards without credentials or cost.
"""
import json
import os

import pandas as pd
import pytest

from mecogen.grn import kg, literature
from mecogen.grn.table import EDGE_COLUMNS, VERIFY_COLUMNS, read_edges, validate_edges, write_edges

network = pytest.mark.skipif(os.environ.get("MECOGEN_NETWORK_TESTS") != "1", reason="set MECOGEN_NETWORK_TESTS=1")


def _row(**kw):
    r = dict.fromkeys(EDGE_COLUMNS, "")
    r.update(regulator="HES1", target="NEUROG3", sign="-", edge_type="transcriptional",
             finding="HES1 represses NEUROG3 transcription.", pmid="111")
    r.update(kw)
    return r


def test_table_roundtrip_and_validation(tmp_path):
    df = pd.DataFrame([_row(), _row(sign="x", pmid="", finding="")])
    probs = validate_edges(df)
    assert any("sign" in p for p in probs) and any("PMID or DOI" in p for p in probs) and len(probs) == 3
    assert validate_edges(df.iloc[:1]) == []
    for ext in ("csv", "json"):
        write_edges(df.iloc[:1], tmp_path / f"e.{ext}")
        back = read_edges(tmp_path / f"e.{ext}")
        assert back[EDGE_COLUMNS].astype(str).equals(df.iloc[:1][EDGE_COLUMNS].astype(str))


def test_taxon():
    assert kg.taxon("Human") == 9606 and kg.taxon("mouse") == 10090 and kg.taxon(7955) == 7955
    with pytest.raises(ValueError):
        kg.taxon("martian")


# ---------------------------------------------------------------- agents with a mock Claude API
def _sdk():
    return pytest.importorskip("anthropic"), pytest.importorskip("httpx2")


def _msg(content, stop):
    return {"id": "msg", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": content,
            "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5}}


def _tool(i, name, inp):
    return {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": inp}


class Script:
    """Mock Messages API: returns the scripted replies in order and keeps every request body."""

    def __init__(self, replies):
        self.replies, self.requests, self.headers = list(replies), [], []

    def __call__(self, request):
        self.requests.append(json.loads(request.content))
        self.headers.append(dict(request.headers))
        return _sdk()[1].Response(200, json=self.replies.pop(0))

    def client(self):
        anthropic, httpx2 = _sdk()
        return anthropic.Anthropic(api_key="test", http_client=anthropic.DefaultHttpxClient(
            transport=httpx2.MockTransport(self)))

    def tool_results(self, k):
        """tool_result blocks sent in request k."""
        return [b for b in self.requests[k]["messages"][-1]["content"] if b.get("type") == "tool_result"]


@pytest.fixture
def offline_literature(monkeypatch):
    def fetch(pmids):
        known = {"111", "222"}
        return {"records": [{"pmid": p, "title": f"paper {p}", "abstract": "HES1 represses NEUROG3.", "pmcid": "",
                             "doi": "", "journal": "J", "year": "2000", "first_author": "A", "pub_types": []}
                            for p in pmids if p in known], "missing": [p for p in pmids if p not in known]}
    monkeypatch.setattr(literature, "fetch_abstracts", fetch)
    monkeypatch.setattr(literature, "pmid_for_doi", lambda doi: "222" if doi == "10.1/x" else "")


def test_construct_loop_and_citation_guard(offline_literature):
    from mecogen.grn import agent
    edge = dict(regulator="HES1", target="NEUROG3", sign="-", edge_type="transcriptional",
                finding="Hes1 knockout derepresses Ngn3.", assay="knockout", context="mouse pancreas",
                doi="", reference="Jensen 2000 Nat Genet")
    s = Script([
        _msg([_tool(1, "record_edge", dict(edge, pmid="111"))], "tool_use"),          # not read yet -> rejected
        _msg([_tool(2, "read_abstracts", {"pmids": ["111"]})], "tool_use"),
        _msg([_tool(3, "record_edge", dict(edge, pmid="111")),
              _tool(4, "record_edge", dict(edge, pmid="111"))], "tool_use"),           # second is a duplicate
        _msg([{"type": "text", "text": json.dumps({"core_genes": [{"symbol": "HES1", "role": "Notch effector"}],
                                                    "summary": "done"})}], "end_turn"),
    ])
    res = agent.construct("mouse", "pancreatic progenitor, endocrine progenitor", "pancreas development",
                          client=s.client(), verbose=False)
    assert len(res.table) == 1 and res.table.iloc[0]["pmid"] == "111" and res.stop_reasons == ["end_turn"]
    assert res.core_genes.iloc[0]["symbol"] == "HES1" and res.summary == "done"
    rejected = s.tool_results(1)[0]
    assert rejected.get("is_error") and "has not been read" in json.dumps(rejected)
    assert "already recorded" in json.dumps(s.tool_results(3)[1])
    req = s.requests[0]
    assert req["model"] == "claude-opus-5-5" and req["thinking"] == {"type": "adaptive"}
    assert req["output_config"]["effort"] == "high" and req["output_config"]["format"]["type"] == "json_schema"
    assert req["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in s.headers[0]["anthropic-beta"]
    tools = {t["name"]: t for t in req["tools"]}
    assert {"search_pubmed", "read_abstracts", "read_fulltext", "record_edge"} <= set(tools)
    assert tools["record_edge"]["strict"] is True
    system = req["system"] if isinstance(req["system"], str) else req["system"][0]["text"]
    assert "construction agent" in system and req["cache_control"] == {"type": "ephemeral"}


def test_verify_guards_and_not_checked(offline_literature):
    from mecogen.grn import agent
    table = pd.DataFrame([_row(pmid="111"), _row(pmid="", doi="10.1/x"), _row(target="PAX4", sign="+", pmid="999")])
    v = dict(direction_ok="yes", sign_ok="yes", context_ok="yes", checked_sources="PMID:111 abstract", issues="")
    s = Script([
        _msg([_tool(1, "record_verdict", dict(v, row_id=0, verdict="supported", conflicting_refs=[]))], "tool_use"),
        _msg([_tool(2, "read_abstracts", {"pmids": ["111", "999"]}),
              _tool(3, "record_verdict", dict(v, row_id=1, verdict="supported", conflicting_refs=[]))], "tool_use"),
        _msg([_tool(4, "record_verdict", dict(v, row_id=0, verdict="supported", conflicting_refs=["555"])),
              _tool(5, "record_verdict", dict(v, row_id=0, verdict="supported", conflicting_refs=[])),
              _tool(6, "record_verdict", dict(v, row_id=2, verdict="unverifiable", conflicting_refs=[]))], "tool_use"),
        _msg([{"type": "text", "text": json.dumps({"summary": "row 1 not checked"})}], "end_turn"),
    ])
    res = agent.verify(table, client=s.client(), verbose=False)
    t = res.table
    assert list(t["verdict"]) == ["supported", "not_checked", "unverifiable"]
    assert set(VERIFY_COLUMNS) <= set(t.columns)
    assert "has not been read" in json.dumps(s.tool_results(1)[0])          # row 0 before reading
    assert "find_pmid_for_doi" in json.dumps(s.tool_results(2)[1])          # DOI-only row 1 unresolved
    assert "conflicting_refs not read" in json.dumps(s.tool_results(3)[0])  # unread conflicting ref
    assert res.summary == "row 1 not checked"


# ---------------------------------------------------------------- live web services
@network
def test_live_services():
    reg = kg.string_regulatory(["HES1", "NEUROG3", "NEUROD1"], "human")
    assert ((reg.regulator == "HES1") & (reg.target == "NEUROG3") & (reg.sign == "-")).any()
    tf, missing = kg.tf_flags(["SOX9", "DLL1"], "human")
    assert tf == {"SOX9": True, "DLL1": False} and missing == []
    rec = literature.fetch_abstracts(["31068696"])["records"][0]
    assert rec["pmcid"] == "PMC6903417" and rec["doi"] == "10.1038/s41586-019-1168-5"
    assert literature.pmid_for_doi("10.1038/s41586-019-1168-5") == "31068696"
    ft = literature.fulltext_paragraphs("31068696", ["NEUROG3"], max_chars=2000)
    assert ft["available"] and ft["n_matching"] >= 1 and ft["paragraphs"]
