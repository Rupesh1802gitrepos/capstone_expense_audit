"""Pure-Python GST helpers: GSTIN format + checksum, state codes.

GSTIN = 15 chars: 2-digit state code + 10-char PAN + entity no. + 'Z' + check character.
The check character is a mod-36 checksum over the first 14 chars (same formula the GST portal uses).
"""
from __future__ import annotations

import re

GSTIN_PATTERN = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

STATE_CODES: dict[str, str] = {
    "01": "Jammu and Kashmir", "02": "Himachal Pradesh", "03": "Punjab", "04": "Chandigarh",
    "05": "Uttarakhand", "06": "Haryana", "07": "Delhi", "08": "Rajasthan", "09": "Uttar Pradesh",
    "10": "Bihar", "11": "Sikkim", "12": "Arunachal Pradesh", "13": "Nagaland", "14": "Manipur",
    "15": "Mizoram", "16": "Tripura", "17": "Meghalaya", "18": "Assam", "19": "West Bengal",
    "20": "Jharkhand", "21": "Odisha", "22": "Chhattisgarh", "23": "Madhya Pradesh", "24": "Gujarat",
    "25": "Daman and Diu", "26": "Dadra and Nagar Haveli and Daman and Diu", "27": "Maharashtra",
    "28": "Andhra Pradesh (old)", "29": "Karnataka", "30": "Goa", "31": "Lakshadweep", "32": "Kerala",
    "33": "Tamil Nadu", "34": "Puducherry", "35": "Andaman and Nicobar Islands", "36": "Telangana",
    "37": "Andhra Pradesh", "38": "Ladakh", "97": "Other Territory", "99": "Centre Jurisdiction",
}


def clean_gstin(g: str | None) -> str | None:
    if not g:
        return None
    g = re.sub(r"[\s\-]", "", str(g)).upper()
    return g or None


def gstin_check_char(first14: str) -> str:
    """Mod-36 check character for the first 14 chars of a GSTIN."""
    total = 0
    for i, ch in enumerate(first14):
        product = _CHARS.index(ch) * (2 if i % 2 else 1)  # weights 1,2,1,2,...
        total += product // 36 + product % 36
    return _CHARS[(36 - total % 36) % 36]


def gstin_format_ok(g: str) -> bool:
    return bool(GSTIN_PATTERN.match(g))


def gstin_checksum_ok(g: str) -> bool:
    return gstin_format_ok(g) and gstin_check_char(g[:14]) == g[14]


def gstin_state(g: str | None) -> str | None:
    """2-digit state code of a GSTIN, or None if missing/unknown."""
    if not g or len(g) < 2 or g[:2] not in STATE_CODES:
        return None
    return g[:2]
