"""The claim pipeline graph: START -> ocr -> validation -> END.
Duplicate || Policy, Summary, Router get added here next."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from expense_audit.agents.ocr_agent import make_ocr_node
from expense_audit.agents.validation_agent import make_validation_node
from expense_audit.state import ClaimState


def build_graph(llm=None, today=None):
    """llm: override the OCR vision model (tests). today: fix the validation reference date (tests)."""
    g = StateGraph(ClaimState)
    g.add_node("ocr", make_ocr_node(llm))
    g.add_node("validation", make_validation_node(today=today))
    g.add_edge(START, "ocr")
    g.add_edge("ocr", "validation")
    g.add_edge("validation", END)  # TODO: "validation" -> duplicate || policy
    return g.compile()
