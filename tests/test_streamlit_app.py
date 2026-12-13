"""Service layer (what the UI calls) + the Streamlit app renders without errors (AppTest, no browser)."""
from __future__ import annotations

from pathlib import Path

from expense_audit.graph import build_graph
from expense_audit.service import ClaimService
from expense_audit.store.checkpoints import sqlite_checkpointer
from expense_audit.store.claims_db import ClaimsStore
from tests.test_graph import OCR_SAREE
from tests.test_ocr_agent import FakeVisionLLM
from tests.test_summary_router import CLEAN_MEAL, png

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def make_service(tmp_path, answers, cp=None, db=None):
    store = ClaimsStore(db or tmp_path / "claims.db")
    cp = cp or tmp_path / "cp.db"
    g = build_graph(llm=FakeVisionLLM(answers), store=store, save_bills=True, use_policy_llm=False,
                    use_summary_llm=False, checkpointer=sqlite_checkpointer(cp), reports_dir=tmp_path / "rep")
    return ClaimService(graph=g, store=store, checkpoint_db=str(cp))


def test_service_flagged_claim_review_flow(tmp_path):
    svc = make_service(tmp_path, [OCR_SAREE])
    claim = {"claim_id": "S1", "employee_id": "E1", "claim_form": {"claim_date": "2026-12-01"},
             "bills": [{"content": png("RUBY"), "filename": "2.png"}]}
    nodes = [n for n, _ in svc.submit(claim)]
    assert nodes[:3] == ["precheck", "ocr", "validation"] and {"duplicate", "policy"} <= set(nodes)
    assert nodes[-1] == "__interrupt__" and "summary" in nodes and "router" in nodes
    assert svc.is_waiting("S1")
    pend = svc.pending_reviews()
    assert pend[0]["claim_id"] == "S1" and pend[0]["high_flags"] >= 1 and pend[0]["hint"] == "reject"
    st = svc.state("S1")
    assert st["_interrupt"]["suggested_amount"] == 0 and st["bills"][0]["filename"] == "2.png"

    new = svc.resume("S1", {"decision": "reject", "comment": "Personal (3.1)", "reviewer": "M1"})
    assert new["decision"]["status"] == "rejected" and not svc.is_waiting("S1")
    assert svc.pending_reviews() == []
    assert svc.decisions()[0]["claim_id"] == "S1"
    assert svc.report("S1")["decision"]["comment"] == "Personal (3.1)"


def test_service_clean_claim_auto_approved(tmp_path):
    svc = make_service(tmp_path, [CLEAN_MEAL])
    claim = {"claim_id": "OK1", "employee_id": "E1", "bills": [{"content": png("TRISHNA"), "filename": "t.png"}],
             "claim_form": {"claim_date": "2026-12-01", "base_city": "Pune", "trip_start": "2026-11-17",
                            "trip_end": "2026-11-19", "approvals": ["manager"]}}
    nodes = [n for n, _ in svc.submit(claim)]
    assert "auto_approve" in nodes and nodes[-1] == "report"
    assert svc.state("OK1")["decision"]["status"] == "approved" and svc.pending_reviews() == []


def test_streamlit_app_renders():
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    st.cache_resource.clear()
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value.startswith("🧾 Submit an expense claim")
    assert at.button  # "Run audit"


def test_reviewer_and_history_pages_render(tmp_path):
    from streamlit.testing.v1 import AppTest

    import os

    import streamlit as st

    st.cache_resource.clear()   # the app caches its ClaimService; use this test's temp paths
    svc = make_service(tmp_path, [OCR_SAREE, OCR_SAREE], cp=Path(os.environ["CHECKPOINT_DB"]),
                       db=Path(os.environ["CLAIMS_DB_PATH"]))
    for cid in ("S1", "S2"):
        list(svc.submit({"claim_id": cid, "employee_id": "E1", "claim_form": {"claim_date": "2026-12-01"},
                         "bills": [{"content": png("RUBY"), "filename": f"{cid}.png"}]}))
    svc.resume("S2", {"decision": "reject", "comment": "Personal (3.1)", "reviewer": "M1"})

    def review():
        from app.views import reviewer_page
        reviewer_page()

    def history():
        from app.views import history_page
        history_page()

    at = AppTest.from_function(review, default_timeout=60).run()
    assert not at.exception, at.exception
    assert at.title[0].value.startswith("👤 Reviewer inbox")
    assert "S1" in at.dataframe[0].value["Claim"].tolist()
    at.radio[0].set_value("reject")
    at.text_area[0].input("Personal clothing (3.1)")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert svc.decisions()[0]["claim_id"] in ("S1", "S2") and len(svc.decisions()) == 2

    at = AppTest.from_function(history, default_timeout=60).run()
    assert not at.exception, at.exception
    assert at.title[0].value.startswith("📚")


def test_reviewer_approve_uses_policy_amount_not_partial_input(tmp_path):
    import os

    import streamlit as st
    from streamlit.testing.v1 import AppTest

    st.cache_resource.clear()
    # Over-limit meal: total 1300, policy reimbursable 1200 (Jaipur tier2 daily cap)
    over_meal = {**CLEAN_MEAL, "vendor_address": "Jaipur 302001", "subtotal": 1300.0, "tax": {}, "total_amount": 1300.0}
    svc = make_service(tmp_path, [over_meal], cp=Path(os.environ["CHECKPOINT_DB"]),
                       db=Path(os.environ["CLAIMS_DB_PATH"]))
    list(svc.submit({"claim_id": "R1", "employee_id": "E1",
                     "claim_form": {"claim_date": "2026-12-01", "base_city": "Pune",
                                    "trip_start": "2026-11-17", "trip_end": "2026-11-19", "approvals": ["manager"]},
                     "bills": [{"content": png("MEAL"), "filename": "m.png"}]}))

    def review():
        from app.views import reviewer_page
        reviewer_page()

    at = AppTest.from_function(review, default_timeout=60).run()
    assert not at.exception, at.exception
    # Reviewer picks full 'approve' without touching the partial number input (or even if partial box changed)
    at.number_input[0].set_value(500.0)
    at.radio[0].set_value("approve")
    at.button[0].click().run()
    assert not at.exception, at.exception
    dec = svc.decisions()[0]
    assert dec["status"] == "approved" and dec["amount"] == 1200.0
