"""Offline tests for the Validation agent (pure Python, no LLM, no API key).

Bills below copy the numbers printed on the capstone dataset (answer_key.csv) so the
real findings are covered: Jio / Ola total mismatch, missing GSTIN, combined GST line.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expense_audit.agents.validation_agent import make_validation_node, normalise_tax, validate_receipt  # noqa: E402
from expense_audit.config import get_settings  # noqa: E402
from expense_audit.tools.gstin_lookup import lookup_gstin  # noqa: E402
from expense_audit.utils.gst import gstin_check_char, gstin_checksum_ok  # noqa: E402

TODAY = date(2026, 2, 20)
ACTIVE = "27AAPFU0939F1ZV"        # in mock registry, Active
CANCELLED = "07AAFCN8722Q1ZS"     # in mock registry, Cancelled


def bill(**over):
    """A clean, fully valid bill (as the OCR agent stores it: receipt dict with JSON data)."""
    data = {
        "is_receipt": True, "document_status": "original", "currency": "INR",
        "vendor_name": "Udaan Travels", "vendor_gstin": ACTIVE, "buyer_gstin": None,
        "invoice_number": "UT/26/0042", "invoice_date": "2026-02-10",
        "line_items": [{"description": "Cab Mumbai", "quantity": 2, "unit_price": 250, "amount": 500}],
        "subtotal": 500.0, "tax": {"cgst": 12.5, "sgst": 12.5}, "total_amount": 525.0,
        "expense_category": "travel", "confidence": 0.95,
    }
    data.update(over)
    return {"bill": "bill.png", "ok": True, "data": data, "attempts": 1, "error": None}


def run(receipt, today=TODAY):
    return validate_receipt(receipt, today, get_settings())


def msgs(result, severity=None):
    return [f["message"] for f in result["flags"] if severity is None or f["severity"] == severity]


# ---------------------------------------------------------------- GSTIN helpers
def test_gstin_checksum():
    assert gstin_checksum_ok("27AAPFU0939F1ZV")
    assert gstin_checksum_ok("24AAACC1206D1ZM")
    assert not gstin_checksum_ok("27AAPFU0939F1ZX")      # last char wrong
    assert gstin_check_char("27AAPFU0939F1Z") == "V"


def test_mock_registry():
    assert lookup_gstin(ACTIVE)["status"] == "Active"
    assert lookup_gstin(CANCELLED)["status"] == "Cancelled"
    assert lookup_gstin("29ABCDE1234F1Z5")["found"] is False


def test_clean_bill_has_no_flags():
    r = run(bill())
    assert r["checked"] and r["flags"] == []
    assert r["maths"]["result"] == "ok" and r["gstin"]["registry"]["status"] == "Active"


# ---------------------------------------------------------------- 1. maths (dataset bills)
def test_jio_total_mismatch():
    # 02_jio_broadband_total_mismatch: 999.00 + GST 179.82 = 1178.82 but printed 1078.82
    r = run(bill(vendor_name="JIO FIBRE", vendor_gstin="09FGHIJ5678K1Z2", invoice_number="JIO-26-00917",
                 invoice_date="2026-02-05",
                 line_items=[{"description": "Fiber monthly plan", "quantity": 1, "unit_price": 899, "amount": 899},
                             {"description": "Router rental", "quantity": 1, "unit_price": 100, "amount": 100}],
                 subtotal=999.0, tax={"other_tax": 179.82}, total_amount=1078.82))
    high = msgs(r, "high")
    assert len(high) == 1 and "printed 1078.82 vs calculated 1178.82" in high[0]
    assert r["maths"]["result"] == "mismatch"


def test_ola_edited_amount():
    # 06_ola_receipt_edited_amount: items add up to 210 but total charged 710, no GSTIN
    r = run(bill(vendor_name="OLA", vendor_gstin=None, invoice_number="OLA/INV/1934", invoice_date="2026-02-19",
                 line_items=[{"description": "Base fare", "quantity": 1, "unit_price": 180, "amount": 180},
                             {"description": "Convenience fee", "quantity": 1, "unit_price": 20, "amount": 20},
                             {"description": "Taxes", "quantity": 1, "unit_price": 10, "amount": 10}],
                 subtotal=None, tax={}, total_amount=710.0))
    assert any("printed 710.00 vs calculated 210.00" in m for m in msgs(r, "high"))
    assert any("GSTIN missing" in m for m in msgs(r, "medium"))


def test_airtel_combined_gst_is_split_and_total_ok():
    # 01_airtel: subtotal 749 + "CGST + SGST (18%)" 134.82 = 883.82
    r = run(bill(vendor_gstin=ACTIVE, subtotal=749.0, tax={"other_tax": 134.82}, total_amount=883.82,
                 line_items=[{"description": "Postpaid rental plan", "quantity": 1, "unit_price": 699, "amount": 699},
                             {"description": "Data add-on", "quantity": 1, "unit_price": 50, "amount": 50}]))
    t = r["tax_normalised"]
    assert (t["cgst"], t["sgst"], t["other_tax"]) == (67.41, 67.41, 0.0)
    assert r["maths"]["result"] == "ok" and r["flags"] == []


def test_combined_gst_inter_state_becomes_igst():
    t = normalise_tax({"vendor_gstin": ACTIVE, "buyer_gstin": "24AAACC1206D1ZM", "tax": {"other_tax": 90}})
    assert t["igst"] == 90 and t["cgst"] == 0


def test_tax_inclusive_items_are_ok():
    # cab / fuel receipts: line items already include tax
    r = run(bill(subtotal=None, total_amount=630.0, tax={"cgst": 15, "sgst": 15},
                 line_items=[{"description": "Trip fare incl. taxes", "quantity": 1, "unit_price": 630, "amount": 630}]))
    assert r["maths"]["result"] == "ok_tax_inclusive" and r["flags"] == []


def test_round_off_within_tolerance():
    assert run(bill(total_amount=525.6))["flags"] == []


def test_qty_times_rate_and_items_vs_subtotal():
    r = run(bill(line_items=[{"description": "Veg Biryani", "quantity": 2, "unit_price": 280, "amount": 600}]))
    m = msgs(r, "medium")
    assert any("2 x 280.00 = 560.00 but printed 600.00" in x for x in m)
    assert any("add up to 600.00 but subtotal is 500.00" in x for x in m)


def test_saree_bill_discount_and_round_off():
    # receipts/2.png: items 5935 - discount 415.45 + round off 0.47 = subtotal 5520.02; + GST 275.98 = 5796
    r = run(bill(line_items=[{"description": "Saree", "quantity": 1, "unit_price": 5935, "amount": 5935}],
                 discount=415.45, round_off=0.47, subtotal=5520.02,
                 tax={"cgst": 137.99, "sgst": 137.99}, total_amount=5796.0))
    assert r["flags"] == [] and r["maths"]["result"] == "ok"


def test_discount_without_subtotal_and_round_off_on_total():
    # no subtotal printed: 1000 - 100 = 900 + GST 162 = 1062, round off -0.40 -> 1061.60
    r = run(bill(line_items=[{"description": "Shirt", "quantity": 1, "unit_price": 1000, "amount": 1000}],
                 discount=100, round_off=-0.40, subtotal=None,
                 tax={"cgst": 81, "sgst": 81}, total_amount=1061.60))
    assert r["flags"] == [] and r["maths"]["expected_total"] == 1061.60


def test_discount_does_not_hide_real_mismatch():
    r = run(bill(line_items=[{"description": "Saree", "quantity": 1, "unit_price": 5935, "amount": 5935}],
                 discount=100, subtotal=5520.02, tax={"cgst": 137.99, "sgst": 137.99}, total_amount=5796.0))
    assert any("- discount 100.00 = 5835.00 but subtotal is 5520.02" in m for m in msgs(r, "medium"))


# ---------------------------------------------------------------- 2. GST
def test_gstin_problems():
    assert any("invalid format" in m for m in msgs(run(bill(vendor_gstin="12345")), "high"))
    assert any("fails checksum" in m for m in msgs(run(bill(vendor_gstin="09ABCDE1234F1Z5")), "medium"))
    assert any("CANCELLED" in m for m in msgs(run(bill(vendor_gstin=CANCELLED)), "high"))
    unknown = "27AAACR5055K1Z" + gstin_check_char("27AAACR5055K1Z")      # valid checksum, not registered
    assert any("not found in GST registry" in m for m in msgs(run(bill(vendor_gstin=unknown)), "low"))
    assert any("unknown state code 55" in m for m in msgs(run(bill(vendor_gstin="55AAPFU0939F1ZV")), "high"))


def test_gst_charged_without_gstin():
    r = run(bill(vendor_gstin=None))
    assert any("charged but no seller GSTIN" in m for m in msgs(r, "medium"))


def test_small_bill_without_gstin_is_fine():
    r = run(bill(vendor_gstin=None, tax={}, subtotal=150.0, total_amount=150.0,
                 line_items=[{"description": "Tea", "quantity": 3, "unit_price": 50, "amount": 150}]))
    assert r["flags"] == []


def test_cgst_sgst_unequal_and_igst_mix():
    assert any("should be equal" in m for m in msgs(run(bill(tax={"cgst": 20, "sgst": 5})), "medium"))
    r = run(bill(tax={"cgst": 5, "sgst": 5, "igst": 15}))
    assert any("together with CGST/SGST" in m for m in msgs(r, "high"))


def test_state_code_vs_tax_type():
    inter = run(bill(buyer_gstin="24AAACC1206D1ZM"))                       # 27 -> 24 with CGST/SGST
    assert any("inter-state should be IGST" in m for m in msgs(inter, "medium"))
    intra = run(bill(buyer_gstin="27AAPFU0939F1ZV", tax={"igst": 25}))     # same state with IGST
    assert any("intra-state should be CGST + SGST" in m for m in msgs(intra, "medium"))


def test_foreign_currency_skips_gst():
    r = run(bill(currency="USD", vendor_gstin=None))
    assert msgs(r) == ["Bill currency is USD; GST checks skipped"]


# ---------------------------------------------------------------- 3. date
def test_future_and_old_dates():
    assert any("in the future" in m for m in msgs(run(bill(invoice_date="2026-03-01")), "high"))
    assert any("days old" in m for m in msgs(run(bill(invoice_date="2025-10-01")), "medium"))


def test_age_limit_from_env(monkeypatch):
    monkeypatch.setenv("VALIDATION_MAX_BILL_AGE_DAYS", "5")
    assert any("limit is 5 days" in m for m in msgs(run(bill())))


# ---------------------------------------------------------------- 4. required fields + skipping
def test_missing_required_fields():
    r = run(bill(invoice_number=None, invoice_date=None))
    assert msgs(r, "medium") == ["Missing required fields: invoice number, invoice date"]


def test_failed_ocr_and_non_bill_are_skipped():
    assert validate_receipt({"bill": "x", "ok": False, "data": None}, TODAY)["skipped_reason"] == "OCR failed"
    assert run(bill(is_receipt=False))["skipped_reason"] == "not a bill"


# ---------------------------------------------------------------- node
def test_node_output_and_claim_date():
    state = {"claim_form": {"claim_date": "2026-02-20"},
             "receipts": [bill(), bill(total_amount=999.0)]}
    out = make_validation_node()(state)
    assert [v["checked"] for v in out["validations"]] == [True, True]
    assert len(out["flags"]) == 1
    f = out["flags"][0]
    assert f["source"] == "validation" and f["severity"] == "high" and f["bill"] == "bill.png"


def test_node_with_custom_gstin_api():
    calls = []

    def fake_api(g):
        calls.append(g)
        return {"found": True, "status": "Suspended"}

    out = make_validation_node(today=TODAY, lookup=fake_api)({"receipts": [bill()]})
    assert calls == [ACTIVE] and "SUSPENDED" in out["flags"][0]["message"]


def test_travel_claim_window_uses_trip_end_date():
    # Flight booked 110 days before claim_date, but trip ended 20 days before claim_date -> within 90d window (3.2, 6.2)
    old_booking = bill(invoice_date="2025-11-02", expense_category="travel")
    out_ok = make_validation_node(today=TODAY)({
        "claim_form": {"trip_end": "2026-01-31"},
        "receipts": [old_booking],
    })
    assert out_ok["flags"] == []

    # Trip ended 100 days ago -> flagged
    out_late = make_validation_node(today=TODAY)({
        "claim_form": {"trip_end": "2025-11-12"},
        "receipts": [old_booking],
    })
    assert any("Trip ended" in f["message"] for f in out_late["flags"])

    # Medical bill still uses invoice_date (5.2), even if trip_end is recent
    med = bill(vendor_name="Apollo Pharmacy", invoice_date="2025-11-02", expense_category="other")
    out_med = make_validation_node(today=TODAY)({
        "claim_form": {"trip_end": "2026-01-31"},
        "receipts": [med],
    })
    assert any("days old" in f["message"] for f in out_med["flags"])
