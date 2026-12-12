"""Streamlit UI for the expense-claim audit pipeline.

    streamlit run app/streamlit_app.py            # http://localhost:8501

Pages
  Submit claim    employee fills the claim form, uploads bills, watches the agents run
  Reviewer inbox  claims paused at human review: see bills + findings, approve / partial / reject
  History         decided claims and their reports

Paths (data/, reports/, faiss_index/) and models come from .env, so the same app runs on a laptop,
in Docker or on EC2 (see README "Run the UI").
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.views import history_page, reviewer_page, service, submit_page  # noqa: E402
from expense_audit.config import get_settings  # noqa: E402

st.set_page_config(page_title="Expense Claim Audit", page_icon="🧾", layout="wide")


def main() -> None:
    s = get_settings()
    with st.sidebar:
        st.markdown("### Expense Claim Audit")
        st.caption("LangGraph multi-agent capstone")
        try:
            waiting = len(service().pending_reviews())
        except Exception:  # noqa: BLE001
            waiting = 0
        st.caption(f"LLM: {s.llm_provider} · {s.ocr_model}")
        st.caption(f"Embeddings: {s.embeddings_provider} · auto-approve ≤ ₹{s.auto_approve_limit:,.0f}")
        if waiting:
            st.warning(f"{waiting} claim(s) waiting for review")
    nav = st.navigation([st.Page(submit_page, title="Submit claim", icon="🧾", default=True),
                         st.Page(reviewer_page, title="Reviewer inbox", icon="👤", url_path="review"),
                         st.Page(history_page, title="History", icon="📚", url_path="history")])
    nav.run()


main()
