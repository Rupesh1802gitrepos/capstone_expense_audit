"""Mock GSTIN verification API (for the demo).

The real thing would call the GST portal / a GSP API ("Search Taxpayer"). Here a small fake
registry answers in the same shape, so the Validation agent code does not change when a real
API is plugged in later: just swap `lookup_gstin`.

Response: {"gstin", "found", "status" ("Active" | "Cancelled" | "Suspended" | None),
           "legal_name", "trade_name", "state_code", "source": "mock"}
"""
from __future__ import annotations

from typing import Any

from expense_audit.utils.gst import clean_gstin

# Checksum-valid GSTINs, made up for the demo (not real businesses).
MOCK_REGISTRY: dict[str, dict[str, Any]] = {
    "27AAPFU0939F1ZV": {"status": "Active", "legal_name": "Udaan Travels LLP", "trade_name": "Udaan Travels"},
    "24AAACC1206D1ZM": {"status": "Active", "legal_name": "Coastal Hotels Pvt Ltd", "trade_name": "Coastal Residency"},
    "29AAGCS4863P1ZG": {"status": "Active", "legal_name": "Spice Garden Foods Pvt Ltd", "trade_name": "Spice Garden Restaurant"},
    "07AAFCN8722Q1ZS": {"status": "Cancelled", "legal_name": "Northline Cabs Pvt Ltd", "trade_name": "Northline Cabs"},
    "09AABCM3321L1ZI": {"status": "Suspended", "legal_name": "Metro Fuels", "trade_name": "Metro Fuels"},
}


def lookup_gstin(gstin: str | None) -> dict[str, Any]:
    g = clean_gstin(gstin) or ""
    rec = MOCK_REGISTRY.get(g)
    return {
        "gstin": g,
        "found": rec is not None,
        "status": rec["status"] if rec else None,
        "legal_name": rec["legal_name"] if rec else None,
        "trade_name": rec["trade_name"] if rec else None,
        "state_code": g[:2] if g else None,
        "source": "mock",
    }
