"""Offline evaluation of the validation agent against labelled cases.

Run from the project root:
    python evals/run_validation_eval.py
    python evals/run_validation_eval.py --min-accuracy 0.8   (exit code 1 if lower; useful for CI)

Ground truth in validation_cases.json comes from the expense policy,
NOT from what the system currently outputs.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from expense_audit.agents.validation_agent import validate_receipt  # noqa: E402
from expense_audit.config import get_settings  # noqa: E402

TODAY = date(2026, 2, 20)
RANK = {"low": 1, "medium": 2, "high": 3}
CASES_FILE = Path(__file__).with_name("validation_cases.json")

CLEAN_BILL = {
    "is_receipt": True, "document_status": "original", "currency": "INR",
    "vendor_name": "Udaan Travels", "vendor_gstin": "27AAPFU0939F1ZV", "buyer_gstin": None,
    "invoice_number": "UT/26/0042", "invoice_date": "2026-02-10",
    "line_items": [{"description": "Cab Mumbai", "quantity": 2, "unit_price": 250, "amount": 500}],
    "subtotal": 500.0, "tax": {"cgst": 12.5, "sgst": 12.5}, "total_amount": 525.0,
    "expense_category": "travel", "confidence": 0.95,
}


def build_receipt(overrides):
    data = copy.deepcopy(CLEAN_BILL)
    data.update(overrides)
    return {"bill": "bill.png", "ok": True, "data": data, "attempts": 1, "error": None}


def worst_severity(flags):
    return max((RANK.get(str(f.get("severity", "")).lower(), 0) for f in flags), default=0)


def run_case(case, settings):
    threshold = RANK[case.get("min_severity", "medium")]
    try:
        result = validate_receipt(build_receipt(case["overrides"]), TODAY, settings)
        flags = result["flags"]
        error = None
    except Exception as exc:
        flags, error = [], f"{type(exc).__name__}: {exc}"
    predicted = worst_severity(flags) >= threshold
    return {
        "id": case["id"], "why": case["why"], "clause": case.get("clause", ""),
        "expected": case["expect_flag"], "predicted": predicted,
        "passed": error is None and predicted == case["expect_flag"],
        "flags": [f"{str(f.get('severity')).upper()}: {f.get('message')}" for f in flags],
        "error": error,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-accuracy", type=float, default=0.0)
    args = parser.parse_args()

    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    settings = get_settings()
    results = [run_case(c, settings) for c in cases]

    print(f"\n{'case':34} {'expected':9} {'actual':9} result")
    print("-" * 66)
    for r in results:
        exp = "flag" if r["expected"] else "clean"
        act = "flag" if r["predicted"] else "clean"
        print(f"{r['id']:34} {exp:9} {act:9} {'PASS' if r['passed'] else 'FAIL'}")

    tp = sum(1 for r in results if r["expected"] and r["predicted"])
    fp = sum(1 for r in results if not r["expected"] and r["predicted"])
    fn = sum(1 for r in results if r["expected"] and not r["predicted"])
    tn = sum(1 for r in results if not r["expected"] and not r["predicted"])
    passed = sum(1 for r in results if r["passed"])
    accuracy = passed / len(results)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0

    print(f"\nPassed {passed}/{len(results)}   accuracy {accuracy:.0%}   "
          f"precision {precision:.0%}   recall {recall:.0%}")
    print(f"Confusion: caught {tp}, missed {fn}, false alarms {fp}, correctly clean {tn}")

    failures = [r for r in results if not r["passed"]]
    if failures:
        print("\n=== Failures (what the system actually said) ===")
        for r in failures:
            print(f"\n{r['id']}  [clause {r['clause']}]  {r['why']}")
            print(f"  expected: {'flag' if r['expected'] else 'clean'}")
            if r["error"]:
                print(f"  CRASH: {r['error']}")
            elif r["flags"]:
                for line in r["flags"]:
                    print(f"  - {line}")
            else:
                print("  - (no flags raised)")

    return 0 if accuracy >= args.min_accuracy else 1


if __name__ == "__main__":
    raise SystemExit(main())