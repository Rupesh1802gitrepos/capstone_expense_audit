"""The claim pipeline graph:

    START -> precheck -+-> ocr -> validation -> +-> duplicate -+-> summary -> router -+-> auto_approve -+-> report -> END
                       |                        +-> policy ----+                     +-> human_review -+
                       |                                                                   ^ (interrupt)
                       +-> already_processed (every bill seen before: 0 LLM calls) --------+

- precheck (agents/precheck.py): exact same file already processed -> not sent to OCR / LLM again.

- Duplicate and Policy run in parallel; both append to `flags` (additive reducer in state.py).
- summary waits for BOTH (join edge ["duplicate", "policy"] -> "summary").
- router is plain Python (agents/router.py): writes `route`, then a conditional edge picks
  auto_approve or human_review. human_review pauses with interrupt() until a reviewer answers;
  that needs a checkpointer (pass `checkpointer=sqlite_checkpointer()` and a thread_id config).
- report saves reports/<claim_id>.json + the decision in data/claims.db and "notifies" (log).
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from expense_audit.agents.duplicate_agent import make_duplicate_node
from expense_audit.agents.ocr_agent import make_ocr_node
from expense_audit.agents.policy_agent import make_policy_node
from expense_audit.agents.precheck import already_processed_node, make_precheck_node, route_after_precheck
from expense_audit.agents.review import auto_approve_node, human_review_node, make_report_node
from expense_audit.agents.router import route_after_router, router_node
from expense_audit.agents.summary_agent import make_summary_node
from expense_audit.agents.validation_agent import make_validation_node
from expense_audit.state import ClaimState


def build_graph(llm=None, today=None, *, store=None, save_bills=None, policy_llm=None, policy_index=None,
                use_policy_llm=None, summary_llm=None, use_summary_llm=None, checkpointer=None, reports_dir=None):
    """All arguments are optional overrides, mainly for tests:
    llm: OCR vision model. today: validation reference date. store: ClaimsStore (default data/claims.db).
    save_bills: store bills for future duplicate checks. policy_llm / policy_index / use_policy_llm: policy judge.
    summary_llm / use_summary_llm: summary writer. checkpointer: needed to pause/resume at human_review."""
    g = StateGraph(ClaimState)
    g.add_node("precheck", make_precheck_node(store=store))
    g.add_node("already_processed", already_processed_node)
    g.add_node("ocr", make_ocr_node(llm))
    g.add_node("validation", make_validation_node(today=today))
    g.add_node("duplicate", make_duplicate_node(store=store, save=save_bills))
    g.add_node("policy", make_policy_node(llm=policy_llm, index=policy_index, use_llm=use_policy_llm, store=store))
    g.add_node("summary", make_summary_node(llm=summary_llm, use_llm=use_summary_llm))
    g.add_node("router", router_node)
    g.add_node("auto_approve", auto_approve_node)
    g.add_node("human_review", human_review_node)
    g.add_node("report", make_report_node(store=store, reports_dir=reports_dir))

    g.add_edge(START, "precheck")
    g.add_conditional_edges("precheck", route_after_precheck, {"ocr": "ocr", "already_processed": "already_processed"})
    g.add_edge("already_processed", "human_review")
    g.add_edge("ocr", "validation")
    g.add_edge("validation", "duplicate")          # fan-out: both run in parallel
    g.add_edge("validation", "policy")
    g.add_edge(["duplicate", "policy"], "summary")  # join: waits for both
    g.add_edge("summary", "router")
    g.add_conditional_edges("router", route_after_router, {"auto_approve": "auto_approve",
                                                           "human_review": "human_review"})
    g.add_edge("auto_approve", "report")
    g.add_edge("human_review", "report")
    g.add_edge("report", END)
    return g.compile(checkpointer=checkpointer)
