"""Offline tests: Summary agent, Router, human review (interrupt + SQLite checkpointer) and report."""
from __future__ import annotations

import io
import json

import pytest
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command
from PIL import Image, ImageDraw

from expense_audit.agents.review import normalise_decision
from expense_audit.agents.router import auto_approve_check, router_node
from expense_audit.agents.summary_agent import make_summary_node, risk_score, template_draft
from expense_audit.graph import build_graph
from expense_audit.store.checkpoints import sqlite_checkpointer, thread_config
from expense_audit.store.claims_db import ClaimsStore
from tests.test_graph import OCR_SAREE
from tests.test_ocr_agent import FakeVisionLLM


def flag(sev, src="policy", msg="[3.1] Personal expense: clothing", bill="2.png"):
    return {"severity": sev, "source": src, "message": msg, "bill": bill}


def clean_state(**over):
    st = {"claim_id": "C1", "employee_id": "E1", "ocr_confidence": 0.95,
          "receipts": [{"bill": "a.png", "ok": True, "data": {"vendor_name": "Cafe", "total_amount": 900.0,
                                                             "invoice_date": "2026-11-18"}}],
          "duplicates": [{"bill": "a.png", "status": "unique"}],
          "policy_results": [{"bill": "a.png", "category": "meals", "reimbursable": 900.0}],
          "policy_summary": {"compliant": True, "bills_total": 900.0, "reimbursable_total": 900.0},
          "flags": []}
    st.update(over)
    return st


# ---------------------------------------------------------------- router
def test_clean_claim_auto_approves():
    ok, reasons = auto_approve_check(clean_state())
    assert ok and "within Rs 25,000" in reasons[0]
    assert router_node(clean_state())["route"] == "auto_approve"


def test_low_flags_are_notes_unless_configured(monkeypatch):
    st = clean_state(flags=[flag("low", "validation", "GSTIN not found in registry")])
    assert auto_approve_check(st)[0]
    monkeypatch.setenv("ROUTER_BLOCK_ON_LOW", "true")
    assert not auto_approve_check(st)[0]


@pytest.mark.parametrize("over,why", [
    ({"flags": [flag("high")]}, "1 HIGH flag(s) from policy"),
    ({"flags": [flag("medium", "validation", "Total mismatch")]}, "1 MEDIUM flag(s) from validation"),
    ({"ocr_confidence": 0.5}, "Low OCR confidence"),
    ({"duplicates": [{"bill": "a.png", "status": "possible_duplicate"}]}, "a.png possible_duplicate"),
    ({"policy_summary": {"compliant": True, "bills_total": 30000, "reimbursable_total": 30000}}, "above auto-approve"),
    ({"policy_summary": {"compliant": False, "bills_total": 900, "reimbursable_total": 0}}, "not compliant"),
    ({"receipts": [{"bill": "a.png", "ok": False, "data": None}]}, "No bill could be read"),
])
def test_router_sends_to_human(over, why):
    out = router_node(clean_state(**over))
    assert out["route"] == "human_review" and any(why in r for r in out["route_reasons"])


# ---------------------------------------------------------------- summary
def test_risk_score():
    assert risk_score(clean_state()) == (0, "low")
    assert risk_score(clean_state(flags=[flag("high"), flag("high")])) == (70, "high")
    assert risk_score(clean_state(flags=[flag("medium"), flag("low")])) == (14, "low")


def test_template_summary_for_personal_bill():
    st = clean_state(flags=[flag("high"), flag("low", "validation", "GSTIN not found")],
                     policy_summary={"compliant": False, "bills_total": 5796.0, "reimbursable_total": 0.0})
    d = template_draft(st)
    assert d.reviewer_hint == "reject"
    assert d.key_reasons[0].clause == "3.1" and d.key_reasons[0].severity == "high"
    assert "Reimbursable Rs 0.00 of Rs 5,796.00" in d.summary_text


def test_summary_node_without_llm():
    out = make_summary_node(use_llm=False)(clean_state())
    s = out["claim_summary"]
    assert s["recommendation"] == "approve" and s["written_by"] == "template" and s["reviewer_hint"] == "approve"


class FakeLLM:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def with_structured_output(self, schema, **kw):
        def run(msgs):
            self.calls.append(msgs)
            if isinstance(self.answer, Exception):
                raise self.answer
            return schema.model_validate(self.answer)
        return RunnableLambda(run)


def test_summary_node_with_llm_python_keeps_numbers():
    llm = FakeLLM({"summary_text": "Saree bill Rs 5,796 is a personal purchase (3.1).", "reviewer_hint": "reject",
                   "key_reasons": [{"reason": "Clothing", "clause": "3.1", "source": "policy", "severity": "high"}]})
    st = clean_state(flags=[flag("high")], policy_summary={"compliant": False, "bills_total": 5796.0,
                                                          "reimbursable_total": 0.0})
    s = make_summary_node(llm=llm, use_llm=True)(st)["claim_summary"]
    assert s["written_by"] == "llm" and s["summary_text"].startswith("Saree bill")
    assert s["recommendation"] == "human_review" and s["risk_score"] == 35   # from Python, not the LLM
    assert "[3.1] Personal expense" in llm.calls[0][1].content


def test_summary_llm_failure_uses_template():
    out = make_summary_node(llm=FakeLLM(RuntimeError("overloaded")), use_llm=True)(clean_state())
    assert out["claim_summary"]["written_by"] == "template"
    assert out["flags"][0]["source"] == "summary" and out["flags"][0]["severity"] == "low"


# ---------------------------------------------------------------- reviewer decision
def test_normalise_decision():
    st = clean_state(policy_summary={"compliant": False, "bills_total": 5796.0, "reimbursable_total": 0.0})
    d = normalise_decision({"decision": "reject", "reviewer": "M1"}, st)
    assert d["status"] == "rejected" and d["amount"] == 0 and "10.4" in d["notes"][0]
    d = normalise_decision({"decision": "approve_partial", "amount": 9999, "comment": "cap"}, st)
    assert d["status"] == "partially_approved" and d["amount"] == 5796.0       # never above bill total
    d = normalise_decision({"decision": "approve", "reviewer": "E1"}, st)
    assert d["status"] == "escalated" and "11.2" in d["notes"][0]
    assert normalise_decision("approve", clean_state())["amount"] == 900.0
    assert normalise_decision({"decision": "approve", "reviewer": "e1"}, clean_state())["status"] == "escalated"
    with pytest.raises(ValueError):
        normalise_decision({"decision": "maybe"}, st)


def test_summary_includes_own_fallback_flag_in_recommendation(monkeypatch):
    monkeypatch.setenv("ROUTER_BLOCK_ON_LOW", "true")
    out = make_summary_node(llm=FakeLLM(RuntimeError("overloaded")), use_llm=True)(clean_state())
    assert out["claim_summary"]["recommendation"] == "human_review"
    assert out["claim_summary"]["risk_score"] == 2


def test_rejected_claim_records_zero_reimbursable_in_store(tmp_path):
    from datetime import date

    store = ClaimsStore(tmp_path / "claims.db")
    telecom = {
        "is_receipt": True, "document_status": "original", "vendor_name": "Airtel",
        "vendor_address": "Bengaluru", "vendor_gstin": "27AAPFU0939F1ZV", "invoice_number": "AIR-1",
        "invoice_date": "2026-11-05", "currency": "INR",
        "line_items": [{"description": "Postpaid plan", "amount": 1800}],
        "subtotal": 1800.0, "tax": {}, "total_amount": 1800.0, "expense_category": "communication",
        "confidence": 0.95,
    }
    cfg = thread_config("TEL1")
    g = graph(tmp_path, telecom, store)
    g.invoke({"claim_id": "TEL1", "employee_id": "E1", "bills": [{"content": png("AIRTEL"), "filename": "a.png"}],
              "claim_form": {"claim_date": "2026-12-01"}}, cfg)
    g.invoke(Command(resume={"decision": "reject", "comment": "Personal line (3.1)", "reviewer": "M1"}), cfg)
    # Rejected claim should not consume the employee's Nov 2026 telecom allowance
    assert store.category_total("E1", "internet_mobile", date(2026, 11, 1), date(2026, 11, 30)) == 0.0


# ---------------------------------------------------------------- whole graph with interrupt
def png(text: str) -> bytes:
    img = Image.new("RGB", (400, 500), "white")
    ImageDraw.Draw(img).text((20, 20), text, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


CLEAN_MEAL = {
    "is_receipt": True, "document_status": "original", "vendor_name": "Trishna Restaurant",
    "vendor_address": "Fort, Mumbai 400001", "vendor_gstin": "27AAPFU0939F1ZV", "invoice_number": "TR-881",
    "invoice_date": "2026-11-18", "currency": "INR",
    "line_items": [{"description": "Veg Thali", "quantity": 2, "unit_price": 400, "amount": 800}],
    "subtotal": 800.0, "tax": {"cgst": 20, "sgst": 20}, "total_amount": 840.0, "expense_category": "meals",
    "confidence": 0.95,
}


def graph(tmp_path, ocr_answer, store):
    return build_graph(llm=FakeVisionLLM([ocr_answer]), store=store, save_bills=True, use_policy_llm=False,
                       use_summary_llm=False, checkpointer=sqlite_checkpointer(tmp_path / "cp.db"),
                       reports_dir=tmp_path / "reports")


def test_clean_claim_is_auto_approved_end_to_end(tmp_path):
    store = ClaimsStore(":memory:")
    claim = {"claim_id": "OK1", "employee_id": "E1", "bills": [{"content": png("TRISHNA"), "filename": "t.png"}],
             "claim_form": {"claim_date": "2026-12-01", "base_city": "Pune", "trip_start": "2026-11-17",
                            "trip_end": "2026-11-19", "approvals": "manager", "employee_grade": "L2"}}
    out = graph(tmp_path, CLEAN_MEAL, store).invoke(claim, thread_config("OK1"))
    assert [f for f in out["flags"] if f["severity"] != "low"] == []
    assert out["route"] == "auto_approve" and "__interrupt__" not in out
    assert out["decision"]["status"] == "approved" and out["decision"]["amount"] == 840.0
    assert (tmp_path / "reports" / "OK1.json").exists()
    assert store.get_decision("OK1")["decided_by"] == "auto"


def test_flagged_claim_pauses_and_resumes_with_reviewer_decision(tmp_path):
    store = ClaimsStore(":memory:")
    claim = {"claim_id": "SAREE1", "employee_id": "E1", "employee_name": "Anita",
             "bills": [{"content": png("RUBY SAREE"), "filename": "2.png"}],
             "claim_form": {"claim_date": "2026-12-01"}}
    cfg = thread_config("SAREE1")
    out = graph(tmp_path, OCR_SAREE, store).invoke(claim, cfg)
    assert out["route"] == "human_review"
    payload = out["__interrupt__"][0].value
    assert payload["summary"]["reviewer_hint"] == "reject" and payload["suggested_amount"] == 0
    assert "decision" not in out

    # a new graph object (like a new process) resumes from the SQLite checkpoint
    g2 = graph(tmp_path, OCR_SAREE, store)
    bad = g2.invoke(Command(resume={"decision": "dunno"}), cfg)            # invalid -> asked again
    assert "must be approve" in bad["__interrupt__"][0].value["error"]
    done = g2.invoke(Command(resume={"decision": "reject", "reviewer": "M7",
                                     "comment": "Personal clothing purchase (3.1)"}), cfg)
    assert done["decision"]["status"] == "rejected" and done["decision"]["reviewer"] == "M7"
    rep = json.loads((tmp_path / "reports" / "SAREE1.json").read_text())
    assert rep["decision"]["comment"] == "Personal clothing purchase (3.1)"
    assert "rejected" in rep["notification"]["message"] and "10.5" in rep["notification"]["message"]
    assert store.get_decision("SAREE1")["status"] == "rejected"


# ---------------------------------------------------------------- CLI
def test_cli_waits_then_resume(tmp_path, monkeypatch, capsys):
    import expense_audit.llm as llm_mod
    from scripts.run_claim import main

    bill = tmp_path / "2.png"
    bill.write_bytes(png("RUBY SAREE"))
    monkeypatch.setattr(llm_mod, "get_vision_llm", lambda *a, **k: FakeVisionLLM([OCR_SAREE]))
    main([str(bill), "--claim-id", "CLI-T1", "--no-prompt", "--claim-date", "2026-12-01"])
    out = capsys.readouterr().out
    assert "[3.1] Personal expense" in out and "WAITING FOR HUMAN REVIEW" in out
    assert "--resume CLI-T1" in out

    main(["--resume", "CLI-T1", "--decision", "reject", "--comment", "Personal (3.1)", "--reviewer", "M1"])
    out = capsys.readouterr().out
    assert "DECISION: REJECTED" in out and "CLI-T1.json" in out


def test_cli_decision_flag_in_one_go(tmp_path, monkeypatch, capsys):
    import expense_audit.llm as llm_mod
    from scripts.run_claim import main

    bill = tmp_path / "2.png"
    bill.write_bytes(png("RUBY SAREE"))
    monkeypatch.setattr(llm_mod, "get_vision_llm", lambda *a, **k: FakeVisionLLM([OCR_SAREE]))
    main([str(bill), "--decision", "approve_partial", "--amount", "100", "--comment", "goodwill",
          "--claim-date", "2026-12-01", "--no-save"])
    assert "DECISION: PARTIALLY_APPROVED" in capsys.readouterr().out
