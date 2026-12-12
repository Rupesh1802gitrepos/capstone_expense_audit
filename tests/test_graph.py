"""Whole pipeline offline: fake OCR model + fake policy judge, duplicate and policy in parallel."""
from __future__ import annotations

import io

from PIL import Image, ImageDraw

from expense_audit.graph import build_graph
from expense_audit.store.claims_db import ClaimsStore
from tests.test_ocr_agent import FakeVisionLLM
from tests.test_policy_agent import FakeJudge, judgement

OCR_SAREE = {
    "is_receipt": True, "document_status": "original", "vendor_name": "Ruby Saree House Private Limited",
    "vendor_address": "Gopinath Marg, Jaipur 302001", "vendor_gstin": "08AANCR5893G1ZP",
    "invoice_number": "5971-2627", "invoice_date": "2026-11-23", "currency": "INR",
    "line_items": [{"description": "R-3524", "quantity": 1, "unit_price": 3390, "amount": 3390, "hsn_sac": "540710"},
                   {"description": "R-3519", "quantity": 1, "unit_price": 2545, "amount": 2545, "hsn_sac": "540710"}],
    "discount": 415.45, "round_off": 0.47, "subtotal": 5520.02, "tax": {"cgst": 137.99, "sgst": 137.99},
    "total_amount": 5796.0, "expense_category": "other", "confidence": 0.9,
}


def png() -> bytes:
    img = Image.new("RGB", (400, 500), "white")
    ImageDraw.Draw(img).text((20, 20), "RUBY SAREE HOUSE 5971-2627 5796.00", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_pipeline_runs_duplicate_and_policy_in_parallel():
    store = ClaimsStore(":memory:")
    claim = {"bills": [{"content": png(), "filename": "2.png"}], "employee_id": "E1",
             "claim_form": {"claim_date": "2026-12-01", "base_city": "Bengaluru"}}

    def run(claim_id):
        g = build_graph(llm=FakeVisionLLM([OCR_SAREE]), store=store, save_bills=True,
                        policy_llm=FakeJudge([judgement(policy_category="not_covered", is_personal=True,
                                                        compliant=False, summary="Clothing purchase")]),
                        use_policy_llm=True)
        return g.invoke({"claim_id": claim_id, **claim})

    first = run("C1")
    sources = {f["source"] for f in first["flags"]}
    assert "policy" in sources and "duplicate" not in sources
    assert first["duplicates"][0]["status"] == "unique"
    assert first["policy_results"][0]["category"] == "not_covered"
    assert first["policy_summary"]["reimbursable_total"] == 0
    assert first["validations"][0]["checked"]

    second = run("C2")  # exact same file again: precheck stops it before OCR, no LLM call at all
    assert "receipts" not in second and second["route"] == "human_review"
    pre = [f for f in second["flags"] if f["source"] == "precheck"]
    assert pre and pre[0]["severity"] == "high" and "already processed in claim C1" in pre[0]["message"]
    assert second["skipped_bills"][0]["seen_in_claim"] == "C1"


def test_same_file_without_precheck_is_caught_by_duplicate_agent(monkeypatch):
    monkeypatch.setenv("SKIP_KNOWN_BILLS", "false")
    store = ClaimsStore(":memory:")
    claim = {"bills": [{"content": png(), "filename": "2.png"}], "employee_id": "E1",
             "claim_form": {"claim_date": "2026-12-01"}}
    outs = [build_graph(llm=FakeVisionLLM([OCR_SAREE]), store=store, save_bills=True, use_policy_llm=False)
            .invoke({"claim_id": cid, **claim}) for cid in ("C1", "C2")]
    dup = [f for f in outs[1]["flags"] if f["source"] == "duplicate"]
    assert dup and dup[0]["severity"] == "high" and "Exact same file" in dup[0]["message"]
    # flags from all parallel branches are kept (additive reducer), none overwritten
    assert {"duplicate", "policy"} <= {f["source"] for f in outs[1]["flags"]}
