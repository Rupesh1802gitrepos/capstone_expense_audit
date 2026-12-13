"""After the Router: auto_approve | human_review (LangGraph interrupt) -> report.

human_review pauses the graph with `interrupt(payload)`. The run is saved by the checkpointer
(SQLite data/checkpoints.db, thread_id = claim_id), so a reviewer can answer later, even from
another process / the Streamlit UI:

    from langgraph.types import Command
    graph.invoke(Command(resume={"decision": "reject", "comment": "Personal purchase (3.1)",
                                 "reviewer": "manager01"}), {"configurable": {"thread_id": claim_id}})

decision: approve | approve_partial (give "amount") | reject (comment with clause = reason, 10.4).
A reviewer cannot decide their own claim (11.2): it is marked "escalated" instead.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from langgraph.types import interrupt

from expense_audit.config import get_settings, project_path
from expense_audit.state import ClaimState
from expense_audit.store.claims_db import ClaimsStore

log = logging.getLogger(__name__)
DECISIONS = {"approve": "approved", "approved": "approved", "approve_partial": "partially_approved",
             "partial": "partially_approved", "partially_approved": "partially_approved",
             "reject": "rejected", "rejected": "rejected"}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _totals(state: ClaimState) -> tuple[float, float]:
    ps = state.get("policy_summary") or {}
    return float(ps.get("bills_total") or 0), float(ps.get("reimbursable_total") or 0)


def auto_approve_node(state: ClaimState) -> dict[str, Any]:
    _, reimb = _totals(state)
    return {"decision": {"status": "approved", "amount": round(reimb, 2), "by": "auto", "reviewer": None,
                         "comment": "Auto-approved: " + "; ".join(state.get("route_reasons") or []),
                         "decided_at": _now()}}


def review_payload(state: ClaimState) -> dict[str, Any]:
    """What the reviewer sees (CLI prompt / Streamlit)."""
    bills_total, reimb = _totals(state)
    return {"claim_id": state.get("claim_id"), "employee_id": state.get("employee_id"),
            "employee_name": state.get("employee_name"), "bills_total": bills_total,
            "suggested_amount": reimb, "summary": state.get("claim_summary"),
            "why_review": state.get("route_reasons"), "flags": state.get("flags"),
            "skipped_bills": state.get("skipped_bills") or [],
            "options": ["approve", "approve_partial", "reject"]}


def normalise_decision(raw: Any, state: ClaimState) -> dict[str, Any]:
    if isinstance(raw, str):
        raw = {"decision": raw}
    raw = dict(raw or {})
    word = str(raw.get("decision") or raw.get("status") or "").strip().lower()
    status = DECISIONS.get(word)
    if status is None:
        raise ValueError(f"decision must be approve, approve_partial or reject, got {word!r}")
    bills_total, reimb = _totals(state)
    comment = (raw.get("comment") or "").strip()
    reviewer = (raw.get("reviewer") or "").strip() or None
    if status == "approved":
        amount = float(raw["amount"]) if raw.get("amount") not in (None, "") else reimb
    elif status == "partially_approved":
        amount = float(raw["amount"]) if raw.get("amount") not in (None, "") else reimb
    else:
        amount = 0.0
    amount = round(min(max(amount, 0.0), bills_total or amount), 2)
    notes = []
    if status in ("rejected", "partially_approved") and not comment:
        notes.append("No reason given; policy 10.4 asks for the reason with the clause number")
    if reviewer and state.get("employee_id") and reviewer.lower() == str(state["employee_id"]).strip().lower():
        notes.append("Reviewer cannot approve their own claim (11.2); escalated to the next level")
        status, amount = "escalated", 0.0
    return {"status": status, "amount": amount, "by": "human", "reviewer": reviewer, "comment": comment or None,
            "notes": notes, "decided_at": _now()}


def human_review_node(state: ClaimState) -> dict[str, Any]:
    payload = review_payload(state)
    while True:
        answer = interrupt(payload)       # graph pauses here until resumed with Command(resume=...)
        try:
            return {"decision": normalise_decision(answer, state)}
        except ValueError as e:           # ask again
            payload = {**payload, "error": str(e)}


def build_report(state: ClaimState) -> dict[str, Any]:
    d = state.get("decision") or {}
    pol = {r["bill"]: r for r in state.get("policy_results") or [] if "category" in r}
    dup = {x["bill"]: x["status"] for x in state.get("duplicates") or []}
    bills = []
    for r in state.get("receipts") or []:
        data = r.get("data") or {}
        p = pol.get(r.get("bill"), {})
        bills.append({"bill": r.get("bill"), "vendor": data.get("vendor_name"), "invoice_number":
                      data.get("invoice_number"), "date": data.get("invoice_date"), "total": data.get("total_amount"),
                      "category": p.get("category"), "reimbursable": p.get("reimbursable"),
                      "duplicate_check": dup.get(r.get("bill"))})
    for sk in state.get("skipped_bills") or []:
        bills.append({"bill": sk["bill"], "vendor": sk.get("vendor_name"), "invoice_number": sk.get("invoice_number"),
                      "date": sk.get("invoice_date"), "total": sk.get("total_amount"), "category": None,
                      "reimbursable": 0.0, "duplicate_check": f"already processed in claim {sk['seen_in_claim']} "
                                                              f"({sk['status']}), not re-read"})
    bills_total, reimb = _totals(state)
    who = state.get("employee_name") or state.get("employee_id") or "employee"
    status = d.get("status", "pending")
    msg = {"approved": f"Claim {state.get('claim_id')} approved for Rs {d.get('amount', 0):,.2f}; paid to salary "
                       "account within 10 working days (11.1).",
           "partially_approved": f"Claim {state.get('claim_id')} partly approved: Rs {d.get('amount', 0):,.2f} of "
                                 f"Rs {bills_total:,.2f}. Reason: {d.get('comment') or '-'}. You can reply within 15 "
                                 "days via the Finance helpdesk (10.5).",
           "rejected": f"Claim {state.get('claim_id')} rejected. Reason: {d.get('comment') or '-'}. You can reply "
                       "within 15 days via the Finance helpdesk (10.5).",
           "escalated": f"Claim {state.get('claim_id')} escalated to the next approver (11.2)."}.get(status, "")
    return {"claim_id": state.get("claim_id"), "employee_id": state.get("employee_id"), "employee_name":
            state.get("employee_name"), "generated_at": _now(), "decision": d, "route": state.get("route"),
            "route_reasons": state.get("route_reasons"), "bills_total": bills_total, "reimbursable_total": reimb,
            "summary": state.get("claim_summary"), "bills": bills, "flags": state.get("flags"),
            "assumptions": (state.get("policy_summary") or {}).get("assumptions"),
            "notification": {"to": who, "message": msg}}


def _per_bill_reimbursable(state: ClaimState) -> dict[str, float]:
    """Final per-bill reimbursable amounts matching the claim's decision (for future cap checks)."""
    pol = [r for r in state.get("policy_results") or [] if "category" in r and r.get("bill")]
    if not pol:
        return {}
    d = state.get("decision") or {}
    status = d.get("status")
    if status in ("rejected", "escalated"):
        return {r["bill"]: 0.0 for r in pol}
    approved = float(d.get("amount") or 0.0)
    pol_sum = sum(float(r.get("reimbursable") or 0.0) for r in pol)
    if abs(approved - pol_sum) <= 0.01:
        return {r["bill"]: round(float(r.get("reimbursable") or 0.0), 2) for r in pol}
    weights = [float(r.get("reimbursable") or 0.0) for r in pol] if pol_sum > 0 else [
        float(r.get("total") or 0.0) for r in pol
    ]
    w_sum = sum(weights)
    if w_sum <= 0:
        each = round(approved / len(pol), 2)
        return {r["bill"]: each for r in pol}
    return {r["bill"]: round(approved * w / w_sum, 2) for r, w in zip(pol, weights)}


def make_report_node(store: ClaimsStore | None = None, reports_dir: str | Path | None = None
                     ) -> Callable[[ClaimState], dict[str, Any]]:
    def report_node(state: ClaimState) -> dict[str, Any]:
        s = get_settings()
        report = build_report(state)
        text = json.dumps(report, indent=2, default=str)
        out_dir = project_path(reports_dir or s.reports_dir)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{state.get('claim_id') or 'claim'}.json"
            path.write_text(text, encoding="utf-8")
            report["saved_to"] = str(path)
        except OSError as e:
            log.warning("Could not write report: %s", e)
        try:
            db = store or ClaimsStore()
            claim_id = state.get("claim_id") or ""
            db.save_decision(claim_id, state.get("employee_id"),
                             report["decision"],
                             (state.get("claim_summary") or {}).get("risk_score"), text)
            per_bill = _per_bill_reimbursable(state)
            if per_bill and claim_id:
                db.update_claim_reimbursable(claim_id, per_bill)
        except Exception as e:  # noqa: BLE001
            log.warning("Could not save decision: %s", e)
        log.info("NOTIFY %s: %s", report["notification"]["to"], report["notification"]["message"])  # email stub
        return {"report": report}

    return report_node
