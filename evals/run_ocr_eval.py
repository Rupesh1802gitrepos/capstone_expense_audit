"""Offline evaluation of the OCR agent (a fake vision model plays the LLM; no API cost).

Run from the project root:
    python evals/run_ocr_eval.py
    python evals/run_ocr_eval.py --min-accuracy 0.8   (exit code 1 if lower; useful for CI)

Expected outcomes come from the policy and the OCR agent's documented rules,
not from whatever the system happens to output today.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from expense_audit.agents.ocr_agent import _flags_for, extract_receipt  # noqa: E402
from tests.test_ocr_agent import GOOD, FakeVisionLLM  # noqa: E402

MIN_CONF = 0.75
JUNK = {"junk": 1}  # fails the schema, so the agent has to retry


def png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (300, 120), "white").save(buf, format="PNG")
    return buf.getvalue()


def case(cid, why, answers, flags=(0, 0, 0), ok=True, attempts=None, data=None, max_retries=2):
    """flags = expected number of (high, medium, low) flags."""
    return {"id": cid, "why": why, "answers": answers, "flags": tuple(flags), "ok": ok,
            "attempts": attempts, "data": data or {}, "max_retries": max_retries}


CASES = [
    case("O01_clean_bill", "Readable original bill, confidence above threshold",
         [GOOD], (0, 0, 0), attempts=1),
    case("O02_values_normalised", "Messy values are cleaned: Rs. -> INR, 1,300.00 -> 1300.0, "
         "GSTIN upper-case, 05/12/2026 read day-first (Indian format)",
         [GOOD], (0, 0, 0),
         data={"total_amount": 1365.0, "subtotal": 1300.0, "currency": "INR",
               "vendor_gstin": "29ABCDE1234F1Z5", "invoice_date": "2026-12-05"}),
    case("O03_not_a_receipt", "Image is not a bill at all",
         [{**GOOD, "is_receipt": False}], (1, 0, 0)),
    case("O04_duplicate_copy", "Bill marked as a duplicate copy",
         [{**GOOD, "document_status": "duplicate_copy", "document_status_evidence": "DUPLICATE stamp"}], (1, 0, 0)),
    case("O05_void_bill", "Bill marked void",
         [{**GOOD, "document_status": "void", "document_status_evidence": "VOID stamp"}], (1, 0, 0)),
    case("O06_sample_bill", "Sample or specimen bill",
         [{**GOOD, "document_status": "sample", "document_status_evidence": "SAMPLE watermark"}], (1, 0, 0)),
    case("O07_total_unreadable", "Grand total cannot be read",
         [{**GOOD, "total_amount": None, "low_confidence_fields": ["total_amount"]}], (1, 0, 1)),
    case("O08_low_confidence", "Model confidence 0.40 is below the 0.75 threshold",
         [{**GOOD, "confidence": 0.4}], (0, 1, 0)),
    case("O09_confidence_at_threshold", "Boundary: confidence exactly 0.75 is not below the threshold",
         [{**GOOD, "confidence": 0.75}], (0, 0, 0)),
    case("O10_unclear_field", "One field is marked unclear",
         [{**GOOD, "low_confidence_fields": ["vendor_gstin"]}], (0, 0, 1)),
    case("O11_retry_recovers", "First answer fails the schema, second is valid",
         [JUNK, GOOD], (0, 0, 0), attempts=2),
    case("O12_retries_exhausted", "Every answer fails the schema",
         [JUNK, JUNK, JUNK], (1, 0, 0), ok=False),
]


def sev(f):
    return str(f["severity"] if isinstance(f, dict) else f.severity).lower()


def msg(f):
    return f["message"] if isinstance(f, dict) else f.message


def run_case(c):
    llm = FakeVisionLLM(list(c["answers"]))
    try:
        r = extract_receipt(png_bytes(), filename="bill.png", llm=llm,
                            max_retries=c["max_retries"], sleep=lambda s: None)
        flags = _flags_for(r, MIN_CONF)
    except Exception as exc:  # a crash is a failed case, not a stopped run
        return {"id": c["id"], "why": c["why"], "passed": False, "problems": [],
                "flags": [], "error": f"{type(exc).__name__}: {exc}"}

    counts = tuple(sum(1 for f in flags if sev(f) == s) for s in ("high", "medium", "low"))
    problems = []
    if r.ok != c["ok"]:
        problems.append(f"ok: expected {c['ok']}, got {r.ok}")
    if c["attempts"] is not None and r.attempts != c["attempts"]:
        problems.append(f"attempts: expected {c['attempts']}, got {r.attempts}")
    if counts != c["flags"]:
        problems.append(f"flags (high, medium, low): expected {c['flags']}, got {counts}")
    if c["data"]:
        got = r.data.model_dump(mode="json") if r.data is not None else {}
        for key, want in c["data"].items():
            if got.get(key) != want:
                problems.append(f"{key}: expected {want!r}, got {got.get(key)!r}")
    return {"id": c["id"], "why": c["why"], "passed": not problems, "problems": problems,
            "flags": [f"{sev(f).upper()}: {msg(f)}" for f in flags], "error": None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-accuracy", type=float, default=0.0)
    args = parser.parse_args()

    results = [run_case(c) for c in CASES]

    print(f"\n{'case':32} result")
    print("-" * 44)
    for r in results:
        print(f"{r['id']:32} {'PASS' if r['passed'] else 'FAIL'}")

    passed = sum(1 for r in results if r["passed"])
    accuracy = passed / len(results)
    print(f"\nPassed {passed}/{len(results)}   accuracy {accuracy:.0%}")

    failures = [r for r in results if not r["passed"]]
    if failures:
        print("\n=== Failures ===")
        for r in failures:
            print(f"\n{r['id']}: {r['why']}")
            if r["error"]:
                print(f"  CRASH: {r['error']}")
            for p in r["problems"]:
                print(f"  - {p}")
            for line in r["flags"]:
                print(f"  flag raised -> {line}")

    return 0 if accuracy >= args.min_accuracy else 1


if __name__ == "__main__":
    raise SystemExit(main())