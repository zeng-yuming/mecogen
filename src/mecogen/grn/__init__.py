"""Prior-knowledge gene regulatory networks.

kg          knowledge-graph priors: STRING regulatory / functional networks, Gene Ontology annotations
literature  PubMed search and abstracts, PubMed Central full text
agent       construction and verification agents (Claude API; pip install "mecogen[grn]")
table       the edge table format (one row per interaction and supporting paper)
"""
from . import kg, literature
from .table import EDGE_COLUMNS, VERIFY_COLUMNS, edges, read_edges, validate_edges, write_edges


def construct(*args, **kwargs):
    """Construction agent; see mecogen.grn.agent.construct."""
    from .agent import construct as f
    return f(*args, **kwargs)


def verify(*args, **kwargs):
    """Verification agent; see mecogen.grn.agent.verify."""
    from .agent import verify as f
    return f(*args, **kwargs)
