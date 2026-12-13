"""The three pages of the Streamlit app (kept apart from streamlit_app.py so tests can render each)."""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components import STATUS_ICON, bill_image, flags_table, metrics_row, money, results_tabs, summary_box  # noqa: E402
from expense_audit.config import get_settings  # noqa: E402
from expense_audit.policy.cities import TIER1, TIER2  # noqa: E402
from expense_audit.service import NODE_LABELS, ClaimService, new_claim_id  # noqa: E402


@st.cache_resource(show_spinner="Starting pipeline...")
def service() -> ClaimService:
    return ClaimService()


CITIES = sorted(TIER1) + sorted(TIER2 - TIER1)


def _node_note(node: str, u: dict) -> str:
    if node == "ocr":
        ok = sum(1 for r in u.get("receipts") or [] if r.get("ok"))
        conf = u.get("ocr_confidence")
        return f"{ok}/{len(u.get('receipts') or [])} bills read" + (f", confidence {conf:.2f}" if conf else "")
    if node in ("validation", "duplicate", "policy", "summary"):
        f = u.get("flags") or []
        hi = sum(1 for x in f if x["severity"] == "high")
        extra = ""
        if node == "duplicate":
            extra = " · " + ", ".join(f"{d['bill']}: {d['status']}" for d in u.get("duplicates") or [])
        if node == "policy" and u.get("policy_summary"):
            extra = f" · reimbursable {money(u['policy_summary']['reimbursable_total'])}"
        if node == "summary" and u.get("claim_summary"):
            extra = f" · risk {u['claim_summary']['risk_score']}/100"
        return f"{len(f)} flag(s), {hi} high{extra}"
    if node == "precheck":
        n = len(u.get("skipped_bills") or [])
        return f"{n} bill(s) already processed, skipped (no AI calls)" if n else "all bills are new"
    if node == "router":
        return f"→ {u.get('route')}"
    return ""


# ====================================================================== pages
def submit_page() -> None:
    st.title("🧾 Submit an expense claim")
    st.caption("OCR → Validation → Duplicate ∥ Policy (RAG) → Summary → Router → auto-approve or human review")
    s = get_settings()
    files = st.file_uploader("Bills (JPG, PNG, WEBP, PDF)", type=["jpg", "jpeg", "png", "webp", "pdf"],
                             accept_multiple_files=True)
    if files:
        try:
            known = service().known_files([(f.name, f.getvalue()) for f in files])
        except Exception:  # noqa: BLE001
            known = []
        for k in known:
            if k["status"] == "same claim":
                st.warning(f"⚠️ **{k['bill']}** is the same file as **{k['seen_as']}** in this upload; it will be read once.")
            else:
                st.warning(f"⚠️ **{k['bill']}** was already processed in claim **{k['seen_in_claim']}** as "
                           f"'{k['seen_as']}' (decision: {k['status']}). It will NOT be read again and no AI calls "
                           "will be made for it; it will be flagged as a duplicate (3.4).")
    with st.form("claim"):
        c1, c2, c3 = st.columns(3)
        employee_id = c1.text_input("Employee ID", "E101")
        employee_name = c2.text_input("Employee name", "Rupesh")
        grade = c3.selectbox("Grade", ["L1", "L2", "L3", "L4"], index=["L1", "L2", "L3", "L4"].index(s.default_grade))
        c1, c2, c3 = st.columns(3)
        base_city = c1.selectbox("Base city (office)", CITIES, index=CITIES.index(s.default_base_city)
                                 if s.default_base_city in CITIES else 0)
        expense_city = c2.text_input("City of expense (blank = read from bill)")
        claim_date = c3.date_input("Claim date", date.today())
        on_trip = st.checkbox("Expenses are from business travel")
        trip = st.date_input("Trip dates (start, end)", (date.today() - timedelta(days=3), date.today() - timedelta(days=1)))
        purpose = st.text_input("Business purpose", placeholder="e.g. Client visit Jaipur")
        c1, c2 = st.columns(2)
        attendees = c1.text_input("Attendees (working meal / client event, incl. you)", placeholder="Rupesh, Anita")
        clients = c2.text_input("Client guests (name, company)", placeholder="R. Mehta - Acme")
        c1, c2, c3 = st.columns(3)
        approvals = c1.multiselect("Prior approvals held", ["manager", "dept_head", "finance_head", "cfo"])
        documents = c2.multiselect("Extra documents attached", ["prescription", "boarding_pass", "insurer_letter"])
        claimed = c3.number_input("Claimed amount (₹, 0 = total of bills)", min_value=0.0, step=100.0)
        go = st.form_submit_button("Run audit", type="primary", width="stretch")

    if go:
        if not files:
            st.error("Upload at least one bill.")
            return
        form = {"employee_grade": grade, "base_city": base_city, "expense_city": expense_city or None,
                "claim_date": claim_date.isoformat(), "purpose": purpose or None,
                "attendees": attendees, "client_attendees": clients, "approvals": approvals, "documents": documents,
                "claimed_amount": claimed or None}
        if on_trip and isinstance(trip, (tuple, list)) and len(trip) == 2:
            form["trip_start"], form["trip_end"] = trip[0].isoformat(), trip[1].isoformat()
        claim_id = new_claim_id()
        claim = {"claim_id": claim_id, "employee_id": employee_id, "employee_name": employee_name,
                 "claim_form": form, "bills": [{"content": f.getvalue(), "filename": f.name} for f in files]}
        with st.status(f"Auditing claim {claim_id}...", expanded=True) as box:
            try:
                for node, upd in service().submit(claim):
                    if node == "__interrupt__":
                        st.write("⏸️ Paused for human review")
                        continue
                    st.write(f"✔️ **{NODE_LABELS.get(node, node)}** {_node_note(node, upd)}")
            except Exception as e:  # noqa: BLE001
                box.update(label=f"Failed: {e}", state="error")
                st.exception(e)
                return
            box.update(label=f"Claim {claim_id} audited", state="complete", expanded=False)
        st.session_state["last_claim"] = claim_id

    cid = st.session_state.get("last_claim")
    if cid:
        state = service().state(cid)
        st.subheader(f"Claim {cid}")
        d = state.get("decision")
        if d:
            who = "automatically" if d.get("by") == "auto" else f"by reviewer {d.get('reviewer') or ''}".strip()
            msg = f"{STATUS_ICON.get(d['status'], '')} {d['status'].upper()} {who} for {money(d['amount'])}. {d.get('comment') or ''}"
            if d["status"] == "approved":
                st.success(msg)
            elif d["status"] in ("partially_approved", "escalated"):
                st.warning(msg)
            else:
                st.error(msg)
        elif state.get("_interrupt"):
            st.warning("👤 Sent to a human reviewer. Open **Reviewer inbox** to decide.")
        metrics_row(state)
        results_tabs(state, key=cid)


def reviewer_page() -> None:
    st.title("👤 Reviewer inbox")
    st.caption("Claims the Router sent for human review (policy 10.3). Only a human can reject or reduce a claim (10.4).")
    svc = service()
    pending = svc.pending_reviews()
    if not pending:
        st.success("Nothing waiting for review.")
        done = st.session_state.get("just_decided")
        if done:
            st.info(done)
        return
    df = pd.DataFrame(pending).rename(columns={"claim_id": "Claim", "employee_id": "Employee", "bills": "Bills",
                                              "bills_total": "Total ₹", "suggested": "Suggested ₹",
                                              "risk_score": "Risk", "hint": "Hint", "high_flags": "High flags"})
    st.dataframe(df.drop(columns=["employee_name"]), hide_index=True, width="stretch")
    cid = st.selectbox("Open claim", [p["claim_id"] for p in pending])
    state = svc.state(cid)
    payload = state.get("_interrupt") or {}
    metrics_row(state)
    left, right = st.columns([3, 2])
    with left:
        summary_box(state)
        flags_table(state.get("flags") or [], key=f"rev_{cid}")
    with right:
        for b in state.get("bills") or []:
            img = bill_image(b)
            if img:
                st.image(img, caption=b.get("filename") or Path(b.get("path", "bill")).name,
                         width="stretch")
    with st.expander("Full audit details"):
        results_tabs(state, key=f"r_{cid}")

    st.subheader("Decision")
    if payload.get("error"):
        st.error(payload["error"])
    with st.form(f"decide_{cid}"):
        c1, c2, c3 = st.columns([1, 2, 1])
        reviewer = c1.text_input("Reviewer ID", "manager01")
        hint = (state.get("claim_summary") or {}).get("reviewer_hint", "approve")
        options = ["approve", "approve_partial", "reject"]
        decision = c2.radio("Decision", options, index=options.index(hint) if hint in options else 0, horizontal=True)
        amount = c3.number_input("Amount ₹ (partial)", min_value=0.0,
                                 value=float(payload.get("suggested_amount") or 0.0), step=100.0)
        comment = st.text_area("Reason (with clause number, e.g. 'Personal clothing purchase, 3.1')")
        submit = st.form_submit_button("Submit decision", type="primary")
    if submit:
        if decision != "approve" and not comment.strip():
            st.error("Give a reason with the clause number for partial approval or rejection (policy 10.4).")
            return
        new = svc.resume(cid, {"decision": decision, "amount": amount if decision == "approve_partial" else None,
                               "comment": comment, "reviewer": reviewer})
        d = new.get("decision") or {}
        msg = f"{cid}: {STATUS_ICON.get(d.get('status'), '')} {d.get('status')} {money(d.get('amount'))}"
        for n in d.get("notes") or []:
            msg += f" · {n}"
        st.session_state["just_decided"] = msg
        st.rerun()


def history_page() -> None:
    st.title("📚 Decided claims")
    svc = service()
    rows = svc.decisions()
    if not rows:
        st.info("No decisions yet.")
        return
    df = pd.DataFrame(rows)
    df["status"] = df["status"].map(lambda x: f"{STATUS_ICON.get(x, '')} {x}")
    st.dataframe(df, hide_index=True, width="stretch")
    cid = st.selectbox("Report for claim", [r["claim_id"] for r in rows])
    rep = svc.report(cid)
    if rep:
        st.markdown(f"**Notification to {rep['notification']['to']}:** {rep['notification']['message']}")
        summary_box({"claim_summary": rep.get("summary"), "route": rep.get("route"),
                     "route_reasons": rep.get("route_reasons")})
        import json

        st.download_button("Download report JSON", json.dumps(rep, indent=2, default=str),
                           file_name=f"{cid}.json", mime="application/json")


