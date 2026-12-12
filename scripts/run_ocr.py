"""Run the pipeline (OCR -> Validation) on one or more bills.

    python -m scripts.run_ocr sample_data/sample_receipt.jpg
    python -m scripts.run_ocr bill1.jpg bill2.pdf --provider openai
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run OCR + Validation on bills")
    ap.add_argument("files", nargs="+", help="bill images or PDFs")
    ap.add_argument("--provider", choices=["gemini", "openai", "anthropic"], help="override LLM_PROVIDER")
    ap.add_argument("--model", help="override OCR_MODEL")
    args = ap.parse_args()

    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if args.model:
        os.environ["OCR_MODEL"] = args.model
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from expense_audit.graph import build_graph

    out = build_graph().invoke({"claim_id": "CLI-TEST", "bills": [{"path": f} for f in args.files]})
    print(json.dumps({k: out.get(k) for k in ("receipts", "ocr_confidence", "validations", "flags")}, indent=2, default=str))

    print("\n===== FLAGS =====")
    for f in out.get("flags") or []:
        print(f"[{f['severity'].upper():6}] {f['source']:10} {f.get('bill') or '-'}: {f['message']}")


if __name__ == "__main__":
    main()
