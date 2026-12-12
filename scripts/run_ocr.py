"""Kept for old commands: same as scripts/run_claim.py (now runs the whole pipeline).

    python -m scripts.run_ocr sample_data/sample_receipt.jpg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_claim import main  # noqa: E402

if __name__ == "__main__":
    main()
