"""Same bill file again -> no OCR / LLM call (Rupesh: 'same bills pe dubara LLM call na ho')."""
from __future__ import annotations

from langgraph.types import Command

from expense_audit.graph import build_graph
from expense_audit.service import ClaimService
from expense_audit.store.checkpoints import sqlite_checkpointer, thread_config
from expense_audit.store.claims_db import ClaimsStore
from tests.test_graph import OCR_SAREE
from tests.test_ocr_agent import FakeVisionLLM
from tests.test_summary_router import CLEAN_MEAL, png


class CountingLLM(FakeVisionLLM):
    """Fake OCR model that counts calls; an empty answer list means any call fails the test."""


def run(store, tmp_path, claim_id, bills, answers, emp="E1"):
    ocr = CountingLLM(answers)
    g = build_graph(llm=ocr, store=store, save_bills=True, use_policy_llm=False, use_summary_llm=False,
                    checkpointer=sqlite_checkpointer(tmp_path / "cp.db"), reports_dir=tmp_path / "rep")
    out = g.invoke({"claim_id": claim_id, "employee_id": emp, "bills": bills,
                    "claim_form": {"claim_date": "2026-12-01"}}, thread_config(claim_id))
    return out, ocr, g


def test_same_file_again_makes_no_llm_call(tmp_path):
    store = ClaimsStore(":memory:")
    bill = {"content": png("RUBY SAREE"), "filename": "2.png"}
    first, ocr1, _ = run(store, tmp_path, "C1", [bill], [OCR_SAREE])
    assert len(ocr1.calls) == 1 and first["skipped_bills"] == []

    second, ocr2, g = run(store, tmp_path, "C2", [{**bill, "filename": "renamed.png"}], [], emp="E2")
    assert ocr2.calls == []                                   # no OCR call
    assert "receipts" not in second and "policy_results" not in second   # nothing else ran either
    assert len(second["bills"]) == 1                          # original bills preserved for UI image rendering
    sk = second["skipped_bills"][0]
    assert sk["seen_in_claim"] == "C1" and sk["seen_as"] == "2.png" and sk["status"] == "no decision yet"
    msg = second["flags"][0]["message"]
    assert "already processed in claim C1" in msg and "different employee (E1)" in msg
    assert second["claim_summary"]["reviewer_hint"] == "reject" and second["route"] == "human_review"
    assert second["__interrupt__"]                            # waiting for a human

    done = g.invoke(Command(resume={"decision": "reject", "comment": "Duplicate (3.4)", "reviewer": "M1"}),
                    thread_config("C2"))
    assert done["report"]["bills"][0]["duplicate_check"].startswith("already processed in claim C1")


def test_decision_of_earlier_claim_is_shown(tmp_path):
    store = ClaimsStore(":memory:")
    bill = {"content": png("TRISHNA"), "filename": "t.png"}
    g = build_graph(llm=FakeVisionLLM([CLEAN_MEAL]), store=store, save_bills=True, use_policy_llm=False,
                    use_summary_llm=False, checkpointer=sqlite_checkpointer(tmp_path / "cp.db"),
                    reports_dir=tmp_path / "rep")
    g.invoke({"claim_id": "OK1", "employee_id": "E1", "bills": [bill],
              "claim_form": {"claim_date": "2026-12-01", "base_city": "Pune", "trip_start": "2026-11-17",
                             "trip_end": "2026-11-19", "approvals": "manager"}}, thread_config("OK1"))
    again, ocr, _ = run(store, tmp_path, "OK2", [bill], [])
    assert ocr.calls == [] and "decision: approved" in again["flags"][0]["message"]


def test_changed_file_goes_through_full_pipeline(tmp_path):
    store = ClaimsStore(":memory:")
    run(store, tmp_path, "C1", [{"content": png("RUBY 5796"), "filename": "2.png"}], [OCR_SAREE])
    edited = {**OCR_SAREE, "invoice_date": "2026-11-28"}
    out, ocr, _ = run(store, tmp_path, "C2", [{"content": png("RUBY 5796 edited"), "filename": "R2.png"}], [edited])
    assert len(ocr.calls) == 1 and out["skipped_bills"] == []
    dup = [f for f in out["flags"] if f["source"] == "duplicate"]
    assert dup and "Same invoice number" in dup[0]["message"]           # tampering still caught


def test_mixed_claim_only_new_bill_is_read(tmp_path):
    store = ClaimsStore(":memory:")
    old = {"content": png("RUBY SAREE"), "filename": "2.png"}
    run(store, tmp_path, "C1", [old], [OCR_SAREE])
    new = {"content": png("TRISHNA"), "filename": "t.png"}
    out, ocr, _ = run(store, tmp_path, "C2", [old, new], [CLEAN_MEAL])
    assert len(ocr.calls) == 1                                          # only t.png
    assert [r["bill"] for r in out["receipts"]] == ["t.png"]
    assert [s["bill"] for s in out["skipped_bills"]] == ["2.png"]
    assert out["route"] == "human_review"                               # HIGH precheck flag blocks auto-approve


def test_same_file_twice_in_one_claim_read_once(tmp_path):
    store = ClaimsStore(":memory:")
    b = {"content": png("RUBY SAREE"), "filename": "a.png"}
    out, ocr, _ = run(store, tmp_path, "C1", [b, {**b, "filename": "b.png"}], [OCR_SAREE])
    assert len(ocr.calls) == 1 and out["skipped_bills"][0]["status"] == "same claim"


def test_service_warns_at_upload(tmp_path):
    store = ClaimsStore(tmp_path / "claims.db")
    data = png("RUBY SAREE")
    run(store, tmp_path, "C1", [{"content": data, "filename": "2.png"}], [OCR_SAREE])
    svc = ClaimService(graph=object(), store=store, checkpoint_db=str(tmp_path / "cp.db"))
    known = svc.known_files([("copy.png", data), ("new.png", png("OTHER"))])
    assert [k["bill"] for k in known] == ["copy.png"] and known[0]["seen_in_claim"] == "C1"


def test_switch_off(tmp_path, monkeypatch):
    monkeypatch.setenv("SKIP_KNOWN_BILLS", "false")
    store = ClaimsStore(":memory:")
    b = {"content": png("RUBY SAREE"), "filename": "2.png"}
    run(store, tmp_path, "C1", [b], [OCR_SAREE])
    _, ocr, _ = run(store, tmp_path, "C2", [b], [OCR_SAREE])
    assert len(ocr.calls) == 1
