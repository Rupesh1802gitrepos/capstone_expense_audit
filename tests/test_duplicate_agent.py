"""Offline tests for the Duplicate agent (SQLite in a temp folder, receipts drawn with PIL).

Scenarios copy the sample bills: Ruby Saree House challan 5971-2627 claimed again with the
date changed (2.png vs R2.png), and the City Palace ticket with 400 edited to 4400 (1.png vs R1.png).
"""
from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw

from expense_audit.agents.duplicate_agent import compare, invoice_key, make_duplicate_node, vendor_key
from expense_audit.store.claims_db import ClaimsStore
from expense_audit.utils.image_hash import dhash, hamming


def receipt_png(lines: list[str], seed: int = 0) -> bytes:
    img = Image.new("RGB", (600, 800), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([20 + seed * 7, 20, 580, 120 + seed * 30], outline="black", width=4)
    for i, line in enumerate(lines):
        d.text((40, 150 + i * 40), line, fill="black")
    for i in range(seed + 2):  # different layouts for different vendors
        d.rectangle([40 + i * 90, 600, 100 + i * 90, 700 - seed * 15], fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


SAREE = ["RUBY SAREE HOUSE", "Challan 5971-2627", "Date 23-10-2026", "Grand total 5796.00"]
SAREE_EDIT = ["RUBY SAREE HOUSE", "Challan 5971-2627", "Date 23-08-2026", "Grand total 5796.00"]
TICKET = ["RECEIPT", "City Palace Museum", "000000208747", "TOTAL 400.00"]
TICKET_EDIT = ["RECEIPT", "City Palace Museum", "000000208747", "TOTAL 4400.00"]
UBER = ["UBER", "Trip to Airport", "Fare 630.00"]


def rec(bill, **data):
    return {"bill": bill, "ok": True, "data": {"is_receipt": True, **data}}


def saree_data(date="2026-10-23", total=5796.0, name="Ruby Saree House Private Limited"):
    return dict(vendor_name=name, vendor_gstin="08AANCR5893G1ZP", invoice_number="5971-2627",
                invoice_date=date, total_amount=total)


@pytest.fixture
def store():
    return ClaimsStore(":memory:")


def run(node, claim_id, bills, receipts, emp="E1"):
    return node({"claim_id": claim_id, "employee_id": emp, "employee_name": emp,
                 "bills": [{"content": b, "filename": f"{r['bill']}"} for b, r in zip(bills, receipts)],
                 "receipts": receipts})


# ---------------------------------------------------------------- helpers
def test_keys():
    assert invoice_key("000000208747") == "208747"
    assert invoice_key("INV/26-0042") == "INV260042"
    assert vendor_key("Ruby Saree House Pvt. Ltd.", None) == vendor_key("RUBY SAREE HOUSE PRIVATE LIMITED", None)
    assert vendor_key("x", "08aancr5893g1zp") == "08AANCR5893G1ZP"


def test_image_hash_same_bill_close_different_bill_far():
    a, b = dhash(receipt_png(TICKET), "a.png"), dhash(receipt_png(TICKET_EDIT), "b.png")
    c = dhash(receipt_png(UBER, seed=3), "c.png")
    assert hamming(a, b) <= 10
    assert hamming(a, c) > 10


# ---------------------------------------------------------------- agent
def test_first_claim_is_unique_and_saved(store):
    node = make_duplicate_node(store=store, save=True)
    out = run(node, "C1", [receipt_png(SAREE)], [rec("2.png", **saree_data())])
    assert out["flags"] == [] and out["duplicates"][0]["status"] == "unique"
    assert store.count() == 1


def test_exact_same_file_again(store):
    node = make_duplicate_node(store=store, save=True)
    png = receipt_png(SAREE)
    run(node, "C1", [png], [rec("2.png", **saree_data())])
    out = run(node, "C2", [png], [rec("copy.png", **saree_data())])
    f = out["flags"][0]
    assert f["severity"] == "high" and "Exact same file" in f["message"] and f["source"] == "duplicate"
    assert out["duplicates"][0]["status"] == "duplicate"


def test_same_invoice_different_date_is_altered_copy(store):
    node = make_duplicate_node(store=store, save=True)
    run(node, "C1", [receipt_png(SAREE)], [rec("2.png", **saree_data())])
    out = run(node, "C2", [receipt_png(SAREE_EDIT)], [rec("R2.png", **saree_data(date="2026-08-23",
                                                                                 name="RUBY SAREE HOUSE PVT LTD"))],
              emp="E2")
    msg = out["flags"][0]["message"]
    assert out["flags"][0]["severity"] == "high"
    assert "Same invoice number 5971-2627" in msg and "2026-10-23 -> 2026-08-23" in msg
    assert "different employee" in msg


def test_edited_amount_same_receipt_number(store):
    node = make_duplicate_node(store=store, save=True)
    run(node, "C1", [receipt_png(TICKET)], [rec("1.png", invoice_number="000000208747", invoice_date="2026-10-23",
                                                total_amount=400.0)])
    out = run(node, "C2", [receipt_png(TICKET_EDIT)], [rec("R1.png", invoice_number="208747",
                                                           invoice_date="2026-10-23", total_amount=4400.0)])
    assert "amount Rs 400.0 -> Rs 4400.0" in out["flags"][0]["message"]


def test_near_identical_image_without_invoice_number(store):
    node = make_duplicate_node(store=store, save=True)
    run(node, "C1", [receipt_png(TICKET)], [rec("1.png", invoice_date="2026-10-23", total_amount=400.0)])
    out = run(node, "C2", [receipt_png(TICKET_EDIT)], [rec("R1.png", invoice_date="2026-10-23", total_amount=4400.0)])
    f = out["flags"][0]
    assert f["severity"] == "high" and "almost identical" in f["message"]


def test_same_vendor_date_amount_is_medium(store):
    node = make_duplicate_node(store=store, save=True)
    d = dict(vendor_name="Uber", invoice_date="2026-11-20", total_amount=630.0)
    run(node, "C1", [receipt_png(UBER, seed=3)], [rec("u1.png", **d)])
    out = run(node, "C2", [receipt_png(SAREE)], [rec("u2.png", **d)])  # different picture, same facts
    assert [f["severity"] for f in out["flags"]] == ["medium"]


def test_duplicate_inside_one_claim(store):
    node = make_duplicate_node(store=store, save=False)
    png = receipt_png(SAREE)
    out = run(node, "C1", [png, png], [rec("a.png", **saree_data()), rec("b.png", **saree_data())])
    assert out["duplicates"][0]["status"] == "unique"
    assert out["duplicates"][1]["status"] == "duplicate"
    assert "in this claim" in out["flags"][0]["message"]
    assert store.count() == 0  # save=False


def test_rerun_same_claim_does_not_match_itself(store):
    node = make_duplicate_node(store=store, save=True)
    args = ("C1", [receipt_png(SAREE)], [rec("2.png", **saree_data())])
    run(node, *args)
    assert run(node, *args)["flags"] == []
    assert store.count() == 1


def test_different_bills_no_match(store):
    node = make_duplicate_node(store=store, save=True)
    run(node, "C1", [receipt_png(SAREE)], [rec("2.png", **saree_data())])
    out = run(node, "C2", [receipt_png(UBER, seed=3)], [rec("u.png", vendor_name="Uber", invoice_number="T-1",
                                                            invoice_date="2026-11-20", total_amount=630.0)])
    assert out["flags"] == []


def test_compare_ignores_unrelated_rows():
    cur = {"invoice_key": "1", "vendor_key": "a", "invoice_date": "2026-01-01", "total_amount": 10}
    other = {"claim_id": "X", "bill": "o", "invoice_key": "2", "vendor_key": "b", "invoice_date": "2026-01-01",
             "total_amount": 10}
    assert compare(cur, other, "C", 1.0, 10) is None


def test_store_category_total(store):
    from datetime import date

    store.save_bill({"claim_id": "C1", "employee_id": "E1", "bill": "a", "category": "internet_mobile",
                     "invoice_date": "2026-11-05", "total_amount": 900.0})
    store.save_bill({"claim_id": "C2", "employee_id": "E1", "bill": "b", "category": "internet_mobile",
                     "invoice_date": "2026-12-05", "total_amount": 500.0})
    assert store.category_total("E1", "internet_mobile", date(2026, 11, 1), date(2026, 11, 30)) == 900.0
    assert store.category_total("E1", "internet_mobile", date(2026, 11, 1), date(2026, 11, 30), "C1") == 0.0
    assert store.category_total(None, "internet_mobile", date(2026, 11, 1), date(2026, 11, 30)) == 0.0


def test_failed_ocr_and_non_receipt_are_not_saved(store):
    node = make_duplicate_node(store=store, save=True)
    raw = receipt_png(SAREE)
    run(node, "FAIL1", [raw], [{"bill": "bad.png", "ok": False, "data": None}])
    run(node, "NONREC1", [raw], [{"bill": "selfie.png", "ok": True, "data": {"is_receipt": False}}])
    assert store.count() == 0
