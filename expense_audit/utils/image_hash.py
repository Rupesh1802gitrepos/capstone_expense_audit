"""File fingerprints for the Duplicate agent.

sha256  : exact same file (same photo uploaded twice)
dhash   : 256-bit "difference hash" of the picture (first page for PDFs). Two photos/scans of the
          same paper bill, or an edited copy where only a few digits changed, are 0-3 bits apart;
          different bills are 15+ bits apart even with the same template (checked on sample_data).
"""
from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path
from typing import Optional

from PIL import Image

from expense_audit.utils.documents import load_document

HASH_SIZE = 16


def read_bytes(source: str | Path | bytes) -> bytes:
    return source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dhash(data: bytes, filename: str, size: int = HASH_SIZE) -> Optional[str]:
    try:
        page = load_document(data, filename=filename, max_pdf_pages=1)[0]
        img = Image.open(io.BytesIO(base64.b64decode(page.b64))).convert("L")
    except Exception:  # noqa: BLE001 - unreadable file: no image hash, other checks still run
        return None
    img = img.resize((size + 1, size), Image.Resampling.LANCZOS)
    px = img.load()
    bits = 0
    for y in range(size):
        for x in range(size):
            bits = (bits << 1) | int(px[x, y] > px[x + 1, y])
    return f"{bits:0{size * size // 4}x}"


def hamming(a: Optional[str], b: Optional[str]) -> Optional[int]:
    if not a or not b or len(a) != len(b):
        return None
    return bin(int(a, 16) ^ int(b, 16)).count("1")
