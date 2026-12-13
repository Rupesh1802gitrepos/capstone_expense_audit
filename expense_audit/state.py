"""Shared LangGraph state for the whole claim pipeline.

Each agent node reads what it needs and returns only the keys it changes.
`flags` uses operator.add so parallel nodes (Duplicate || Policy RAG) can both
append flags without overwriting each other.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional, TypedDict


class Flag(TypedDict):
    source: str                     # "ocr", "validation", "duplicate", "policy", ...
    severity: Literal["low", "medium", "high"]
    message: str
    bill: Optional[str]             # which bill the flag is about (file name), if any


class BillInput(TypedDict, total=False):
    path: str                       # file on disk, or
    content: bytes                  # raw bytes (Streamlit upload)
    filename: str


class ClaimState(TypedDict, total=False):
    # ---- input (Streamlit form) ----
    claim_id: str
    employee_id: str
    employee_name: str
    claim_form: dict[str, Any]      # see expense_audit/claim_form.py (grade, base city, trip dates, purpose ...)
    bills: list[BillInput]

    # ---- 0. Precheck (file hash, no LLM) ----
    pending_bills: list[BillInput]       # subset of bills that are new and need OCR / duplicate check
    skipped_bills: list[dict[str, Any]]  # bills already processed in an earlier claim: not sent to OCR / LLM

    # ---- 1. OCR agent ----
    receipts: list[dict[str, Any]]  # one entry per bill: {"bill", "ok", "data", "attempts", "error"}
    ocr_confidence: Optional[float] # lowest confidence across bills

    # ---- 2. Validation agent ----
    validations: list[dict[str, Any]]  # one per bill: {"bill", "checked", "tax_normalised", "maths", "gstin", "flags"}

    # ---- 3a. Duplicate agent (runs in parallel with 3b) ----
    duplicates: list[dict[str, Any]]   # one per bill: {"bill", "status", "matches"}

    # ---- 3b. Policy agent ----
    policy_results: list[dict[str, Any]]  # one per bill: category, limits, violations, clauses
    policy_summary: dict[str, Any]        # claim level: compliant, claimed, reimbursable, assumptions

    # ---- 4. Summary agent ----
    claim_summary: dict[str, Any]         # ClaimSummary: summary_text, recommendation, risk_score, key_reasons

    # ---- 5. Router -> auto_approve | human_review -> report ----
    route: str                            # "auto_approve" | "human_review"
    route_reasons: list[str]              # why it was (not) auto-approved
    decision: dict[str, Any]              # status, amount, by, reviewer, comment, decided_at
    report: dict[str, Any]                # final report (also saved to reports/<claim_id>.json)

    # ---- shared across agents ----
    flags: Annotated[list[Flag], operator.add]
