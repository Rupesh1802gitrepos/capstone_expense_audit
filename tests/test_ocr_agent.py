"""Offline tests for the OCR agent (no API key needed): a fake LLM plays the vision model."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from PIL import Image
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expense_audit.agents.ocr_agent import extract_receipt, make_ocr_node  # noqa: E402
from expense_audit.graph import build_graph  # noqa: E402
from expense_audit.schemas.receipt import ReceiptExtraction  # noqa: E402

GOOD = {
    "is_receipt": True,
    "document_status": "original",
    "vendor_name": "Spice Garden Restaurant",
    "vendor_gstin": "29abcde1234f1z5",
    "invoice_number": "SG/2026/04512",
    "invoice_date": "05/12/2026",
    "currency": "Rs.",
    "line_items": [{"description": "Veg Biryani", "quantity": 2, "unit_price": 280, "amount": 560}],
    "subtotal": "1,300.00",
    "tax": {"cgst": 32.5, "sgst": 32.5},
    "total_amount": 1365.0,
    "payment_mode": "UPI",
    "expense_category": "meals",
    "confidence": 0.93,
}


class FakeVisionLLM:
    """Returns queued answers; mimics with_structured_output(include_raw=True)."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def with_structured_output(self, schema, include_raw=False, **kwargs):
        def run(messages):
            self.calls.append(messages)
            ans = self.answers.pop(0)
            if isinstance(ans, Exception):
                raise ans
            try:
                return {"raw": AIMessage(content=str(ans)), "parsed": schema.model_validate(ans), "parsing_error": None}
            except ValidationError as e:
                return {"raw": AIMessage(content=str(ans)), "parsed": None, "parsing_error": e}

        return RunnableLambda(run)


@pytest.fixture
def bill(tmp_path):
    p = tmp_path / "bill.png"
    Image.new("RGB", (400, 600), "white").save(p)
    return p


def test_schema_normalises_values():
    r = ReceiptExtraction.model_validate(GOOD)
    assert r.vendor_gstin == "29ABCDE1234F1Z5" and r.gstin_format_ok
    assert r.currency == "INR"
    assert str(r.invoice_date) == "2026-12-05"  # day-first
    assert r.subtotal == 1300.0 and r.tax.total == 65.0
    r2 = ReceiptExtraction.model_validate({**GOOD, "discount": "415.45", "round_off": "-0.30"})
    assert (r2.discount, r2.round_off) == (415.45, -0.30)


def test_schema_rejects_bad_values():
    with pytest.raises(ValidationError):
        ReceiptExtraction.model_validate({**GOOD, "invoice_date": "sometime last week"})
    with pytest.raises(ValidationError):
        ReceiptExtraction.model_validate({**GOOD, "total_amount": None})  # total missing, not marked unclear
    with pytest.raises(ValidationError):
        ReceiptExtraction.model_validate({**GOOD, "confidence": 1.7})


def test_retry_fixes_bad_output(bill):
    llm = FakeVisionLLM([{**GOOD, "invoice_date": "??"}, GOOD])
    r = extract_receipt(bill, llm=llm, max_retries=2, sleep=lambda s: None)
    assert r.ok and r.attempts == 2 and len(r.errors) == 1
    # 2nd call carries the validation error back to the model
    assert "rejected by the schema validator" in llm.calls[1][-1].content


def test_retry_on_api_error(bill):
    llm = FakeVisionLLM([RuntimeError("429 rate limit"), GOOD])
    r = extract_receipt(bill, llm=llm, max_retries=2, sleep=lambda s: None)
    assert r.ok and r.attempts == 2


def test_gives_up_after_max_retries(bill):
    llm = FakeVisionLLM([{"junk": 1}] * 3)
    r = extract_receipt(bill, llm=llm, max_retries=2, sleep=lambda s: None)
    assert not r.ok and r.attempts == 3 and len(r.errors) == 3


def test_bad_file_does_not_call_llm(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("hello")
    llm = FakeVisionLLM([])
    r = extract_receipt(p, llm=llm)
    assert not r.ok and "unsupported file type" in r.errors[0] and llm.calls == []


def test_pdf_and_bytes_input():
    import pymupdf as fitz

    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "TOTAL 1365.00")
    pdf_bytes = doc.tobytes()
    llm = FakeVisionLLM([GOOD])
    r = extract_receipt(pdf_bytes, filename="bill.pdf", llm=llm)
    assert r.ok
    image_parts = [c for c in llm.calls[0][1].content if c["type"] == "image_url"]
    assert len(image_parts) == 1 and image_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_node_flags_low_confidence_and_failures(bill, monkeypatch):
    monkeypatch.setenv("OCR_MAX_RETRIES", "0")
    llm = FakeVisionLLM([{**GOOD, "confidence": 0.4, "low_confidence_fields": ["vendor_gstin"]}, {"junk": 1}])
    out = make_ocr_node(llm)({"bills": [{"path": str(bill)}, {"path": str(bill)}]})
    assert [r["ok"] for r in out["receipts"]] == [True, False]
    assert out["ocr_confidence"] == 0.0
    sev = sorted(f["severity"] for f in out["flags"])
    assert sev == ["high", "low", "medium"]


def test_runs_inside_langgraph(bill):
    buf = io.BytesIO()
    Image.open(bill).save(buf, format="PNG")
    graph = build_graph(llm=FakeVisionLLM([GOOD]))
    out = graph.invoke({"claim_id": "C1", "bills": [{"content": buf.getvalue(), "filename": "upload.png"}]})
    assert out["receipts"][0]["data"]["total_amount"] == 1365.0
    assert [f for f in out["flags"] if f["source"] == "ocr"] == []
    assert out["validations"][0]["checked"]  # validation node ran after OCR


@pytest.mark.parametrize("status", ["duplicate_copy", "void", "cancelled", "sample", "proforma"])
def test_non_original_bill_gets_high_flag(bill, status):
    ans = {**GOOD, "document_status": status, "document_status_evidence": "SAMPLE DOCUMENT watermark"}
    out = make_ocr_node(FakeVisionLLM([ans]))({"bills": [{"path": str(bill)}]})
    high = [f for f in out["flags"] if f["severity"] == "high"]
    assert len(high) == 1 and status.upper() in high[0]["message"]


def test_document_status_is_required():
    bad = {k: v for k, v in GOOD.items() if k != "document_status"}
    with pytest.raises(ValidationError):
        ReceiptExtraction.model_validate(bad)
