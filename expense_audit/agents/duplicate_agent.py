"""3a. Duplicate agent: is this bill already claimed? (policy clause 3.4). No LLM.

For every bill of the claim it compares against
  - all bills of earlier claims in the SQLite store (data/claims.db), and
  - the bills before it in the same claim.

Checks (strongest first):
  1. Same file (sha256)                                        -> high  "exact duplicate file"
  2. Same vendor + invoice number, same date and amount        -> high  "duplicate invoice"
  3. Same vendor + invoice number, different date or amount    -> high  "same invoice no, altered copy?"
  4. Same vendor + date + amount (no invoice number match)     -> medium "possible duplicate"
  5. Picture almost identical (dhash distance <= threshold)    -> medium "near-identical image, edited copy?"
     (raised to high when the date or amount differs: a re-photographed bill with changed numbers)

Writes `duplicates` (one entry per bill with its matches) and `flags` (source="duplicate"),
then saves the bills to the store so later claims are checked against them.
Runs in parallel with the Policy agent after Validation.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Optional

from expense_audit.config import get_settings
from expense_audit.policy.rules import classify
from expense_audit.claim_form import parse_claim_form
from expense_audit.state import ClaimState, Flag
from expense_audit.store.claims_db import ClaimsStore
from expense_audit.utils.image_hash import dhash, hamming, read_bytes, sha256

_LEGAL = re.compile(r"\b(private|pvt|limited|ltd|llp|inc|co|company|the|and)\b")


def vendor_key(name: Optional[str], gstin: Optional[str]) -> Optional[str]:
    if gstin:
        return re.sub(r"[^0-9A-Z]", "", gstin.upper())
    if not name:
        return None
    k = _LEGAL.sub(" ", name.lower())
    k = re.sub(r"[^a-z0-9]", "", k)
    return k or None


def invoice_key(no: Optional[str]) -> Optional[str]:
    if not no:
        return None
    k = re.sub(r"[^0-9A-Z]", "", str(no).upper()).lstrip("0")
    return k or None


def _same_vendor(a: dict, b: dict) -> bool:
    if a.get("vendor_gstin") and b.get("vendor_gstin"):
        return a["vendor_gstin"] == b["vendor_gstin"]
    na, nb = vendor_key(a.get("vendor_name"), None), vendor_key(b.get("vendor_name"), None)
    if na and nb:
        return na == nb or na in nb or nb in na
    return True  # vendor unreadable on one side: let invoice number / date / amount decide


def _amount_eq(a: Optional[float], b: Optional[float], tol: float) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def _where(row: dict, claim_id: Optional[str]) -> str:
    if row.get("claim_id") == claim_id:
        return f"bill '{row['bill']}' in this claim"
    who = f" by {row.get('employee_name') or row.get('employee_id')}" if (row.get("employee_name") or
                                                                         row.get("employee_id")) else ""
    return f"bill '{row['bill']}' in claim {row['claim_id']}{who}"


def compare(cur: dict[str, Any], other: dict[str, Any], claim_id: Optional[str], tol: float,
            max_dist: int) -> Optional[dict[str, Any]]:
    """Return a match dict if `other` looks like the same bill as `cur`, else None."""
    where = _where(other, claim_id)
    other_emp = (other.get("employee_id") and cur.get("employee_id") and other["employee_id"] != cur["employee_id"])
    extra = " (claimed by a different employee)" if other_emp else ""
    same_date = cur.get("invoice_date") and cur.get("invoice_date") == other.get("invoice_date")
    same_amt = _amount_eq(cur.get("total_amount"), other.get("total_amount"), tol)
    dist = hamming(cur.get("image_hash"), other.get("image_hash"))
    img = f"; images {dist} bits apart" if dist is not None and dist <= max_dist else ""

    def m(kind: str, severity: str, msg: str) -> dict[str, Any]:
        return {"kind": kind, "severity": severity, "message": msg + extra, "matched_claim": other.get("claim_id"),
                "matched_bill": other.get("bill"), "image_distance": dist}

    if cur.get("file_sha256") and cur["file_sha256"] == other.get("file_sha256"):
        return m("exact_file", "high", f"Exact same file as {where}")

    if cur.get("invoice_key") and cur["invoice_key"] == other.get("invoice_key") and _same_vendor(cur, other):
        if same_date and same_amt:
            return m("duplicate_invoice", "high",
                     f"Invoice {cur.get('invoice_number')} from {cur.get('vendor_name') or 'same vendor'} "
                     f"({cur.get('invoice_date')}, Rs {cur.get('total_amount')}) already claimed as {where}")
        diffs = []
        if not same_date:
            diffs.append(f"date {other.get('invoice_date')} -> {cur.get('invoice_date')}")
        if not same_amt:
            diffs.append(f"amount Rs {other.get('total_amount')} -> Rs {cur.get('total_amount')}")
        return m("altered_copy", "high",
                 f"Same invoice number {cur.get('invoice_number')} as {where} but {', '.join(diffs)}: "
                 f"possible altered copy{img}")

    if (same_date and same_amt and cur.get("vendor_key") and cur["vendor_key"] == other.get("vendor_key")):
        return m("same_vendor_date_amount", "medium",
                 f"Same vendor, date {cur.get('invoice_date')} and amount Rs {cur.get('total_amount')} as {where}")

    if dist is not None and dist <= max_dist:
        if same_date and same_amt:
            return m("near_identical_image", "medium", f"Picture is almost identical to {where} "
                     f"({dist} bits apart): same bill photographed again?")
        return m("near_identical_image", "high",
                 f"Picture is almost identical to {where} ({dist} bits apart) but date/amount differ "
                 f"({other.get('invoice_date')}, Rs {other.get('total_amount')} vs {cur.get('invoice_date')}, "
                 f"Rs {cur.get('total_amount')}): possible edited copy")
    return None


def _bill_rows(state: ClaimState) -> list[dict[str, Any]]:
    """One store row per readable bill, with fingerprints."""
    form = parse_claim_form(state.get("claim_form"), state.get("employee_name"))
    bills = state["pending_bills"] if "pending_bills" in state else (state.get("bills") or [])
    rows = []
    for i, rec in enumerate(state.get("receipts") or []):
        d = rec.get("data") or {}
        name = rec.get("bill") or f"bill_{i + 1}"
        src = bills[i] if i < len(bills) else {}
        raw = None
        try:
            raw = src["content"] if "content" in src else read_bytes(src["path"]) if src.get("path") else None
        except OSError:
            raw = None
        fname = src.get("filename") or (str(src.get("path")) if src.get("path") else name)
        cat = classify(d, form, name)[0] if d else None
        is_valid_receipt = bool(rec.get("ok") and d and d.get("is_receipt", True))
        rows.append({
            "claim_id": state.get("claim_id"), "employee_id": state.get("employee_id"),
            "employee_name": state.get("employee_name"), "bill": name, "ok": is_valid_receipt,
            "vendor_name": d.get("vendor_name"), "vendor_gstin": d.get("vendor_gstin"),
            "vendor_key": vendor_key(d.get("vendor_name"), d.get("vendor_gstin")),
            "invoice_number": d.get("invoice_number"), "invoice_key": invoice_key(d.get("invoice_number")),
            "invoice_date": d.get("invoice_date"), "total_amount": d.get("total_amount"), "category": cat,
            "file_sha256": sha256(raw) if raw else None, "image_hash": dhash(raw, fname) if raw else None,
        })
    return rows


def make_duplicate_node(store: ClaimsStore | None = None, save: Optional[bool] = None
                        ) -> Callable[[ClaimState], dict[str, Any]]:
    """store: ClaimsStore (default data/claims.db). save: store the bills after checking (default DUPLICATE_SAVE)."""

    def duplicate_node(state: ClaimState) -> dict[str, Any]:
        s = get_settings()
        db = store or ClaimsStore()
        do_save = s.duplicate_save if save is None else save
        claim_id = state.get("claim_id")
        earlier = db.other_claims(claim_id)
        results, flags, seen = [], [], []
        for row in _bill_rows(state):
            matches = []
            if row["ok"] or row["file_sha256"]:
                for other in earlier + seen:
                    mt = compare(row, other, claim_id, s.amount_tolerance, s.duplicate_image_max_distance)
                    if mt:
                        matches.append(mt)
            matches.sort(key=lambda x: x["severity"] != "high")
            status = "duplicate" if any(x["severity"] == "high" for x in matches) else \
                "possible_duplicate" if matches else "unique"
            results.append({"bill": row["bill"], "status": status, "matches": matches,
                            "invoice_key": row["invoice_key"], "image_hash": row["image_hash"]})
            for x in matches[:3]:  # keep the report short if a bill matches many rows
                flags.append(Flag(source="duplicate", severity=x["severity"], bill=row["bill"],
                                  message=f"[3.4] {x['message']}"))
            seen.append(row)
            if do_save and claim_id and row["ok"]:
                db.save_bill(row)
        return {"duplicates": results, "flags": flags}

    return duplicate_node


def duplicate_node(state: ClaimState) -> dict[str, Any]:
    return make_duplicate_node()(state)
