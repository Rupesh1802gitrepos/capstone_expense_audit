"""5. Router (plain Python, no LLM): auto-approve or send to a human reviewer.

Policy 10.3: "A claim with no flags and a confident reading is approved automatically, within
the approval matrix in Section 11. Any flagged or low-confidence claim goes to a human reviewer."
Section 11: clean claims are auto-approved only up to Rs 25,000 (AUTO_APPROVE_LIMIT).

Auto-approve only when ALL of these hold:
  - at least one bill was read, OCR confidence >= OCR_MIN_CONFIDENCE
  - no HIGH or MEDIUM flag from any agent (LOW flags are notes; ROUTER_BLOCK_ON_LOW=true to block on them too)
  - no duplicate / possible duplicate
  - policy compliant
  - reimbursable amount <= AUTO_APPROVE_LIMIT
Everything else -> human_review. The LLM summary never decides the route.

    graph: ... summary -> router -(route)-> auto_approve | human_review -> report -> END
"""
from __future__ import annotations

from typing import Any

from expense_audit.config import Settings, get_settings
from expense_audit.state import ClaimState


def auto_approve_check(state: ClaimState, s: Settings | None = None) -> tuple[bool, list[str]]:
    """Return (can_auto_approve, reasons). Reasons explain every blocker (or why it passed)."""
    s = s or get_settings()
    reasons: list[str] = []
    receipts = state.get("receipts") or []
    if not any(r.get("ok") for r in receipts):
        reasons.append("No bill could be read")
    conf = state.get("ocr_confidence")
    if conf is not None and conf < s.ocr_min_confidence:
        reasons.append(f"Low OCR confidence {conf:.2f} (< {s.ocr_min_confidence})")

    flags = state.get("flags") or []
    blocking = ("high", "medium", "low") if s.router_block_on_low else ("high", "medium")
    counts = {sev: sum(1 for f in flags if f["severity"] == sev) for sev in ("high", "medium", "low")}
    for sev in blocking:
        if counts[sev]:
            srcs = sorted({f["source"] for f in flags if f["severity"] == sev})
            reasons.append(f"{counts[sev]} {sev.upper()} flag(s) from {', '.join(srcs)}")

    dups = [d for d in state.get("duplicates") or [] if d.get("status") != "unique"]
    if dups:
        reasons.append(f"Duplicate check: {', '.join(d['bill'] + ' ' + d['status'] for d in dups)}")

    ps = state.get("policy_summary") or {}
    if ps and not ps.get("compliant", False):
        reasons.append("Policy check not compliant")
    amount = float(ps.get("reimbursable_total") or 0)
    if amount > s.auto_approve_limit:
        reasons.append(f"Amount Rs {amount:,.2f} above auto-approve limit Rs {s.auto_approve_limit:,.0f} (Section 11)")

    if reasons:
        return False, reasons
    note = f", {counts['low']} low note(s)" if counts["low"] else ""
    return True, [f"No blocking flags{note}; policy compliant; Rs {amount:,.2f} within Rs "
                  f"{s.auto_approve_limit:,.0f} (10.3, Section 11)"]


def router_node(state: ClaimState) -> dict[str, Any]:
    ok, reasons = auto_approve_check(state)
    return {"route": "auto_approve" if ok else "human_review", "route_reasons": reasons}


def route_after_router(state: ClaimState) -> str:
    """Conditional edge: which node runs next."""
    return state.get("route") or "human_review"
