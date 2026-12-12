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
    claim_form: dict[str, Any]      # purpose, trip dates, claimed amount, etc.
    bills: list[BillInput]

    # ---- 1. OCR agent ----
    receipts: list[dict[str, Any]]  # one entry per bill: {"bill", "ok", "data", "attempts", "error"}
    ocr_confidence: Optional[float] # lowest confidence across bills

    # ---- 2. Validation agent ----
    validations: list[dict[str, Any]]  # one per bill: {"bill", "checked", "tax_normalised", "maths", "gstin", "flags"}

    # ---- shared across agents ----
    flags: Annotated[list[Flag], operator.add]
