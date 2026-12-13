"""Reusable Streamlit pieces: flag tables, bill viewer, results tabs."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st

SEV_ICON = {"high": "🔴 HIGH", "medium": "🟠 MEDIUM", "low": "⚪ LOW"}
STATUS_ICON = {"approved": "✅", "partially_approved": "🟡", "rejected": "❌", "escalated": "⏫"}


def money(x: Any) -> str:
    try:
        return f"₹{float(x):,.2f}"
    except (TypeError, ValueError):
        return "-"


def flags_table(flags: list[dict[str, Any]], key: str = "flags") -> None:
    if not flags:
        st.success("No flags raised.")
        return
    order = {"high": 0, "medium": 1, "low": 2}
    rows = [{"Severity": SEV_ICON.get(f["severity"], f["severity"]), "Agent": f["source"],
             "Bill": f.get("bill") or "claim", "Finding": f["message"]}
            for f in sorted(flags, key=lambda f: order.get(f["severity"], 3))]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", key=key)


def bill_image(bill: dict[str, Any]) -> Optional[bytes]:
    """First page of an uploaded bill as image bytes (PDFs rendered)."""
    from expense_audit.utils.documents import load_document

    try:
        src = bill["content"] if "content" in bill else Path(bill["path"])
        name = bill.get("filename") or (Path(bill["path"]).name if bill.get("path") else "bill")
        page = load_document(src, filename=name, max_pdf_pages=1)[0]
        return base64.b64decode(page.b64)
    except Exception:  # noqa: BLE001
        return None


def metrics_row(state: dict[str, Any]) -> None:
    ps = state.get("policy_summary") or {}
    cs = state.get("claim_summary") or {}
    d = state.get("decision") or {}
    c = st.columns(5)
    c[0].metric("Bills", len(state.get("receipts") or []))
    c[1].metric("Bills total", money(ps.get("bills_total")))
    c[2].metric("Reimbursable (policy)", money(ps.get("reimbursable_total")))
    c[3].metric("Risk score", f"{cs.get('risk_score', '-')}/100", cs.get("risk_level"), delta_color="off")
    if d:
        c[4].metric("Decision", f"{STATUS_ICON.get(d.get('status'), '')} {d.get('status', '-')}")
    else:
        c[4].metric("Route", "👤 review" if state.get("route") == "human_review" else state.get("route") or "-")


def summary_box(state: dict[str, Any]) -> None:
    cs = state.get("claim_summary") or {}
    if not cs:
        return
    st.markdown(f"**Summary** _(written by {cs.get('written_by')})_")
    st.info(cs.get("summary_text") or "")
    hint = {"approve": "✅ approve", "approve_partial": "🟡 approve partially", "reject": "❌ reject"}
    st.markdown(f"Reviewer hint: **{hint.get(cs.get('reviewer_hint'), cs.get('reviewer_hint'))}** · "
                f"Recommendation: **{cs.get('recommendation')}**")
    for k in cs.get("key_reasons") or []:
        clause = f"`{k['clause']}` " if k.get("clause") else ""
        st.markdown(f"- {SEV_ICON.get(k['severity'], '')} {clause}{k['reason']} _({k['source']})_")
    if state.get("route_reasons"):
        st.caption(f"Router → {state.get('route')}: " + "; ".join(state["route_reasons"]))


def bills_tab(state: dict[str, Any]) -> None:
    bills_all = state.get("bills") or []
    by_name = {b.get("filename") or (Path(b["path"]).name if b.get("path") else f"bill_{idx + 1}"): b
               for idx, b in enumerate(bills_all)}
    for sk in state.get("skipped_bills") or []:
        st.warning(f"⏭️ {sk['bill']}: already processed in claim {sk['seen_in_claim']} as '{sk['seen_as']}' "
                   f"(decision: {sk['status']}); not read again, no AI calls.")
        img = bill_image(by_name[sk["bill"]]) if sk["bill"] in by_name else None
        if img:
            st.image(img, caption=sk["bill"], width=320)
    pending = state["pending_bills"] if "pending_bills" in state else bills_all
    for i, rec in enumerate(state.get("receipts") or []):
        d = rec.get("data") or {}
        with st.expander(f"🧾 {rec.get('bill')} — {d.get('vendor_name') or 'not read'} — {money(d.get('total_amount'))}",
                         expanded=i == 0):
            left, right = st.columns([2, 3])
            bill_src = by_name.get(rec.get("bill")) or (pending[i] if i < len(pending) else None)
            img = bill_image(bill_src) if bill_src else None
            if img:
                left.image(img, width="stretch")
            if not rec.get("ok"):
                right.error(f"OCR failed: {rec.get('error')}")
                continue
            fields = {k: d.get(k) for k in ("vendor_name", "vendor_gstin", "invoice_number", "invoice_date",
                                             "currency", "subtotal", "discount", "total_amount", "payment_mode",
                                             "expense_category", "document_status", "confidence")}
            fields["tax"] = ", ".join(f"{k.upper()} {v}" for k, v in (d.get("tax") or {}).items() if v)
            right.dataframe(pd.DataFrame([{"Field": k, "Value": "" if v is None else str(v)} for k, v in fields.items()]),
                            hide_index=True, width="stretch")
            if d.get("line_items"):
                right.dataframe(pd.DataFrame(d["line_items"]), hide_index=True, width="stretch")


def validation_tab(state: dict[str, Any]) -> None:
    for v in state.get("validations") or []:
        st.markdown(f"**{v['bill']}**")
        if not v.get("checked"):
            st.warning(f"Skipped: {v.get('skipped_reason')}")
            continue
        m = v.get("maths") or {}
        g = v.get("gstin") or {}
        c = st.columns(3)
        c[0].metric("Maths", m.get("result", "-"), f"expected {m.get('expected_total')}", delta_color="off")
        c[1].metric("GSTIN", g.get("gstin") or "missing",
                    (g.get("registry") or {}).get("status") or ("checksum ok" if g.get("checksum_ok") else ""),
                    delta_color="off")
        c[2].metric("Flags", len(v.get("flags") or []))
        flags_table(v.get("flags") or [], key=f"val_{v['bill']}")


def duplicate_tab(state: dict[str, Any]) -> None:
    for d in state.get("duplicates") or []:
        icon = {"unique": "✅", "possible_duplicate": "🟠", "duplicate": "🔴"}.get(d["status"], "")
        st.markdown(f"**{d['bill']}** — {icon} {d['status']}")
        for m in d.get("matches") or []:
            st.markdown(f"- {SEV_ICON[m['severity']]} {m['message']}")


def policy_tab(state: dict[str, Any]) -> None:
    ps = state.get("policy_summary") or {}
    for a in ps.get("assumptions") or []:
        st.caption(f"Assumption: {a}")
    for r in state.get("policy_results") or []:
        if "category" not in r:
            st.warning(f"{r.get('bill')}: {r.get('skipped_reason')}")
            continue
        ok = "✅ compliant" if r["compliant"] else "⚠️ not compliant"
        st.markdown(f"**{r['bill']}** — `{r['category']}` · {r['city']} ({r['city_tier']}) · {ok} · "
                    f"{money(r['total'])} → reimbursable **{money(r['reimbursable'])}**")
        if r.get("limit"):
            st.caption(f"Limit: {r['limit']}  ·  category from {r['category_reason']}")
        for v in r.get("violations") or []:
            by = " · LLM" if v.get("by") == "llm" else ""
            st.markdown(f"- {SEV_ICON[v['severity']]} **[{v['clause']}] {v['rule']}**{by}: {v['reason']}")
        if r.get("llm_summary"):
            st.caption(f"LLM judge: {r['llm_summary']}")
        if r.get("retrieved_clauses"):
            st.caption("Retrieved policy clauses (FAISS): " + ", ".join(r["retrieved_clauses"]))


def results_tabs(state: dict[str, Any], key: str) -> None:
    tabs = st.tabs(["Summary", "Bills (OCR)", "Validation", "Duplicate", "Policy", "All flags", "Raw JSON"])
    with tabs[0]:
        summary_box(state)
    with tabs[1]:
        bills_tab(state)
    with tabs[2]:
        validation_tab(state)
    with tabs[3]:
        duplicate_tab(state)
    with tabs[4]:
        policy_tab(state)
    with tabs[5]:
        flags_table(state.get("flags") or [], key=f"all_{key}")
    with tabs[6]:
        keys = ("claim_id", "claim_form", "receipts", "validations", "duplicates", "policy_results",
                "policy_summary", "claim_summary", "route", "route_reasons", "decision", "flags")
        st.json(json.loads(json.dumps({k: state.get(k) for k in keys}, default=str)), expanded=False)
