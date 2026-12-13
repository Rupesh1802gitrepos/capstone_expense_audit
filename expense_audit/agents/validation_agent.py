"""2. Validation agent: pure Python rules on the OCR output. No LLM.

Reads `state["receipts"]` (from the OCR agent) and for every bill checks:
  1. Maths     : qty x rate = amount, line items - discount (+ round off) vs subtotal,
                 subtotal + taxes (+ round off) = total
  2. GST       : GSTIN format + checksum + mock registry status, missing GSTIN,
                 CGST == SGST, IGST not together with CGST/SGST, state code vs tax type,
                 combined GST in other_tax split into CGST/SGST (or IGST)
  3. Date      : not in the future, not older than VALIDATION_MAX_BILL_AGE_DAYS
  4. Required  : vendor name, invoice number, invoice date

Writes `validations` (one dict per bill, with the computed numbers) and appends `flags`
with source="validation". The Router later decides on these flags.

Usage as a LangGraph node:
    graph.add_node("validation", validation_node)
"""
from __future__ import annotations

from datetime import date
from typing import Any, Callable, Optional

from expense_audit.config import Settings, get_settings
from expense_audit.state import ClaimState, Flag
from expense_audit.tools.gstin_lookup import lookup_gstin
from expense_audit.utils.gst import (
    STATE_CODES,
    clean_gstin,
    gstin_checksum_ok,
    gstin_format_ok,
    gstin_state,
)

GstinLookup = Callable[[str], dict[str, Any]]


def _r(x: float) -> float:
    return round(x + 0.0, 2)


def _f(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def _num(x: Any) -> float:
    return float(x) if x is not None else 0.0


# ---------------------------------------------------------------- tax normalisation
def normalise_tax(d: dict[str, Any]) -> dict[str, Any]:
    """Return cgst/sgst/igst/cess/other_tax as numbers, with combined GST split.

    Many bills print one line "GST 18%" or "CGST + SGST", which OCR puts in other_tax.
    If no CGST/SGST/IGST was read and the seller has a GSTIN, other_tax is treated as GST:
      - seller and buyer GSTIN in different states -> IGST
      - otherwise (same state, or buyer unknown)   -> half CGST, half SGST
    """
    t = d.get("tax") or {}
    out = {k: _num(t.get(k)) for k in ("cgst", "sgst", "igst", "cess", "other_tax")}
    out["note"] = None
    vendor_state = gstin_state(clean_gstin(d.get("vendor_gstin")))
    buyer_state = gstin_state(clean_gstin(d.get("buyer_gstin")))
    if out["other_tax"] > 0 and out["cgst"] == out["sgst"] == out["igst"] == 0 and vendor_state:
        combined = out["other_tax"]
        if buyer_state and buyer_state != vendor_state:
            out["igst"] = combined
            out["note"] = f"other_tax {_f(combined)} treated as IGST (inter-state)"
        else:
            out["cgst"] = _r(combined / 2)
            out["sgst"] = _r(combined - out["cgst"])
            out["note"] = f"other_tax {_f(combined)} split as CGST {_f(out['cgst'])} + SGST {_f(out['sgst'])}"
        out["other_tax"] = 0.0
    out["gst_total"] = _r(out["cgst"] + out["sgst"] + out["igst"])
    out["total"] = _r(out["gst_total"] + out["cess"] + out["other_tax"])
    return out


# ---------------------------------------------------------------- 1. maths
def check_maths(d: dict[str, Any], tax: dict[str, Any], tol: float) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    issues: list[tuple[str, str]] = []  # (severity, message)
    items = d.get("line_items") or []

    for it in items:
        q, rate, amt = it.get("quantity"), it.get("unit_price"), it.get("amount")
        if q is not None and rate is not None and amt is not None and abs(q * rate - amt) > tol:
            issues.append(("medium", f"Line item '{it.get('description')}': {q:g} x {_f(rate)} = "
                                     f"{_f(q * rate)} but printed {_f(amt)}"))

    amounts = [it["amount"] for it in items if it.get("amount") is not None]
    items_sum = _r(sum(amounts)) if amounts else None
    subtotal, total = d.get("subtotal"), d.get("total_amount")
    discount, round_off = _num(d.get("discount")), _num(d.get("round_off"))
    # round-off can be printed before the subtotal or just before the grand total; it is used once
    round_off_used = False

    net_items = _r(items_sum - discount) if items_sum is not None else None
    if net_items is not None and subtotal is not None and abs(net_items - subtotal) > tol:
        items_include_tax = total is not None and min(abs(items_sum - total), abs(net_items - total)) <= tol
        if round_off and abs(net_items + round_off - subtotal) <= tol:
            round_off_used = True
        elif not items_include_tax:
            less = f" - discount {_f(discount)} = {_f(net_items)}" if discount else ""
            issues.append(("medium", f"Line items add up to {_f(items_sum)}{less} but subtotal is {_f(subtotal)}"))

    base = subtotal if subtotal is not None else net_items
    expected = _r(base + tax["total"]) if base is not None else None
    result = "not_checked"
    if total is not None and expected is not None:
        if round_off and not round_off_used and abs(expected + round_off - total) <= abs(expected - total):
            expected = _r(expected + round_off)
        if abs(expected - total) <= tol:
            result = "ok"
        elif tax["total"] > 0 and abs(base - total) <= tol:
            result = "ok_tax_inclusive"  # amounts already include tax (fuel slips, cab receipts)
        else:
            result = "mismatch"
            tax_part = f" + tax {_f(tax['total'])}" if tax["total"] else ""
            issues.append(("high", f"Total mismatch: printed {_f(total)} vs calculated {_f(expected)} "
                                   f"({_f(base)}{tax_part}), difference {_f(abs(total - expected))}"))

    maths = {"items_sum": items_sum, "discount": discount, "round_off": round_off, "subtotal": subtotal, "tax_total": tax["total"],
             "expected_total": expected, "printed_total": total, "result": result}
    return maths, issues


# ---------------------------------------------------------------- 2. GST
def check_gst(d: dict[str, Any], tax: dict[str, Any], s: Settings,
              lookup: GstinLookup) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    issues: list[tuple[str, str]] = []
    g = clean_gstin(d.get("vendor_gstin"))
    info: dict[str, Any] = {"gstin": g, "format_ok": None, "checksum_ok": None, "state": None, "registry": None}
    total = d.get("total_amount") or 0
    tol = s.amount_tolerance

    if g is None:
        if tax["gst_total"] > 0:
            issues.append(("medium", f"GST {_f(tax['gst_total'])} charged but no seller GSTIN on bill"))
        elif total > s.gstin_required_above:
            issues.append(("medium", f"GSTIN missing on bill of Rs {_f(total)} "
                                     f"(required above Rs {s.gstin_required_above:g})"))
    else:
        info["format_ok"] = gstin_format_ok(g)
        if not info["format_ok"]:
            issues.append(("high", f"Seller GSTIN '{g}' has invalid format"))
        elif g[:2] not in STATE_CODES:
            issues.append(("high", f"Seller GSTIN '{g}' has unknown state code {g[:2]}"))
        else:
            info["state"] = STATE_CODES[g[:2]]
            info["checksum_ok"] = gstin_checksum_ok(g)
            if not info["checksum_ok"]:
                issues.append(("medium", f"Seller GSTIN '{g}' fails checksum (fake or misread)"))
            else:
                reg = lookup(g)
                info["registry"] = reg
                if not reg.get("found"):
                    issues.append(("low", f"Seller GSTIN '{g}' not found in GST registry"))
                elif str(reg.get("status")).lower() != "active":
                    issues.append(("high", f"Seller GSTIN '{g}' is {str(reg.get('status')).upper()} in GST registry"))

    # tax structure
    if tax["igst"] > 0 and (tax["cgst"] > 0 or tax["sgst"] > 0):
        issues.append(("high", f"IGST {_f(tax['igst'])} charged together with CGST/SGST; only one type is allowed"))
    elif (tax["cgst"] > 0 or tax["sgst"] > 0) and abs(tax["cgst"] - tax["sgst"]) > tol:
        issues.append(("medium", f"CGST {_f(tax['cgst'])} and SGST {_f(tax['sgst'])} should be equal"))

    # place of supply: only decidable when the buyer GSTIN is on the bill
    vs, bs = gstin_state(g), gstin_state(clean_gstin(d.get("buyer_gstin")))
    if vs and bs:
        if vs == bs and tax["igst"] > 0:
            issues.append(("medium", f"IGST charged but seller and buyer are both in {STATE_CODES[vs]} "
                                     "(intra-state should be CGST + SGST)"))
        elif vs != bs and (tax["cgst"] > 0 or tax["sgst"] > 0):
            issues.append(("medium", f"CGST/SGST charged but seller is in {STATE_CODES[vs]} and buyer in "
                                     f"{STATE_CODES[bs]} (inter-state should be IGST)"))
    return info, issues


# ---------------------------------------------------------------- 3. date
def _is_travel_bill(d: dict[str, Any]) -> bool:
    cat = str(d.get("expense_category") or "").lower()
    if cat in ("travel", "lodging", "meals"):
        return True
    if cat == "communication":
        return False
    # Check medical keywords so a medical bill submitted alongside a trip still uses bill_date (clause 5.2).
    text = f"{d.get('vendor_name') or ''} {' '.join(str(i.get('description') or '') for i in d.get('line_items') or [])}".lower()
    return not any(w in text for w in ("pharmacy", "chemist", "medical", "hospital", "clinic", "lab", "doctor"))


def check_date(d: dict[str, Any], today: date, max_age_days: int,
               trip_end: Optional[date] = None) -> list[tuple[str, str]]:
    raw = d.get("invoice_date")
    if not raw:
        return []  # reported by required-fields check
    bill_date = raw if isinstance(raw, date) else date.fromisoformat(str(raw))
    if bill_date > today:
        return [("high", f"Bill date {bill_date} is in the future (claim date {today})")]
    # Clauses 3.2 & 6.2: for travel, the 90-day claim window runs from the trip end date.
    if trip_end and trip_end >= bill_date and _is_travel_bill(d):
        age = (today - trip_end).days
        if age > max_age_days:
            return [("medium", f"Trip ended {age} days ago ({trip_end}); claim window is {max_age_days} days")]
        return []
    age = (today - bill_date).days
    if age > max_age_days:
        return [("medium", f"Bill is {age} days old ({bill_date}); limit is {max_age_days} days")]
    return []


# ---------------------------------------------------------------- 4. required fields
REQUIRED_FIELDS = {"vendor_name": "vendor name", "invoice_number": "invoice number", "invoice_date": "invoice date"}
# total_amount is not repeated here: the OCR agent already raises a high flag when it is missing.


def check_required(d: dict[str, Any]) -> list[tuple[str, str]]:
    missing = [label for key, label in REQUIRED_FIELDS.items() if not d.get(key)]
    return [("medium", "Missing required fields: " + ", ".join(missing))] if missing else []


# ---------------------------------------------------------------- one bill
def validate_receipt(receipt: dict[str, Any], today: date, s: Settings | None = None,
                     lookup: GstinLookup = lookup_gstin,
                     trip_end: Optional[date] = None) -> dict[str, Any]:
    """Validate one OCR receipt dict (as stored in state["receipts"])."""
    s = s or get_settings()
    bill = receipt.get("bill")
    d = receipt.get("data")
    out: dict[str, Any] = {"bill": bill, "checked": False, "skipped_reason": None,
                           "tax_normalised": None, "maths": None, "gstin": None, "flags": []}
    if not receipt.get("ok") or not d:
        out["skipped_reason"] = "OCR failed"
        return out
    if not d.get("is_receipt", True):
        out["skipped_reason"] = "not a bill"
        return out

    issues: list[tuple[str, str]] = []
    tax = normalise_tax(d)
    out["tax_normalised"] = tax
    out["maths"], m = check_maths(d, tax, s.amount_tolerance)
    issues += m

    if (d.get("currency") or "INR") == "INR":
        out["gstin"], g = check_gst(d, tax, s, lookup)
        issues += g
    else:
        issues.append(("low", f"Bill currency is {d.get('currency')}; GST checks skipped"))

    issues += check_date(d, today, s.max_bill_age_days, trip_end=trip_end)
    issues += check_required(d)

    out["checked"] = True
    out["flags"] = [Flag(source="validation", severity=sev, bill=bill, message=msg) for sev, msg in issues]
    return out


# ---------------------------------------------------------------- LangGraph node
def _claim_date(state: ClaimState, today: Optional[date]) -> date:
    if today:
        return today
    cd = (state.get("claim_form") or {}).get("claim_date")
    if cd:
        return cd if isinstance(cd, date) else date.fromisoformat(str(cd))
    return date.today()


def _trip_end(state: ClaimState) -> Optional[date]:
    te = (state.get("claim_form") or {}).get("trip_end")
    if not te:
        return None
    try:
        return te if isinstance(te, date) else date.fromisoformat(str(te)[:10])
    except ValueError:
        return None


def make_validation_node(today: Optional[date] = None,
                         lookup: GstinLookup = lookup_gstin) -> Callable[[ClaimState], dict[str, Any]]:
    """Build the node. `today` fixes the reference date (tests); else claim_form['claim_date'] or today."""

    def validation_node(state: ClaimState) -> dict[str, Any]:
        s = get_settings()
        ref = _claim_date(state, today)
        trip_end = _trip_end(state)
        results = [validate_receipt(r, ref, s, lookup, trip_end=trip_end) for r in state.get("receipts") or []]
        flags = [f for r in results for f in r["flags"]]
        return {"validations": results, "flags": flags}

    return validation_node


def validation_node(state: ClaimState) -> dict[str, Any]:
    """Default node: reference date from claim_form['claim_date'] or today."""
    return make_validation_node()(state)
