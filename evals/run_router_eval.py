"""Offline evaluation of the Router: auto-approve versus human review. No LLM, no API cost.

Run from the project root:
    python evals/run_router_eval.py
    python evals/run_router_eval.py --min-accuracy 0.9   (exit code 1 if lower; useful for CI)

Expected routes come from policy clauses 10.3 and 11, not from the current output.
The most important number is "wrongly auto-approved": a claim that should have
gone to a human but was approved automatically.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from expense_audit.agents.router import auto_approve_check, router_node  # noqa: E402

BASE_ENV = {"AUTO_APPROVE_LIMIT": "25000", "ROUTER_BLOCK_ON_LOW": "false", "OCR_MIN_CONFIDENCE": "0.75"}


def flag(sev, src="policy", msg="test flag", bill="a.png"):
    return {"severity": sev, "source": src, "message": msg, "bill": bill}


def clean_state(**over):
    st = {"claim_id": "C1", "employee_id": "E1", "ocr_confidence": 0.95,
          "receipts": [{"bill": "a.png", "ok": True,
                        "data": {"vendor_name": "Cafe", "total_amount": 900.0, "invoice_date": "2026-11-18"}}],
          "duplicates": [{"bill": "a.png", "status": "unique"}],
          "policy_results": [{"bill": "a.png", "category": "meals", "reimbursable": 900.0}],
          "policy_summary": {"compliant": True, "bills_total": 900.0, "reimbursable_total": 900.0},
          "flags": []}
    st.update(over)
    return st


def money(n):
    return {"policy_summary": {"compliant": True, "bills_total": n, "reimbursable_total": n}}


AUTO, REVIEW = "auto_approve", "human_review"

CASES = [
    ("R01_clean_claim", "Clean claim, Rs 900 (clause 10.3)", {}, {}, AUTO),
    ("R02_exactly_25000", "Rs 25,000 is 'up to Rs 25,000' (clause 11)", money(25000), {}, AUTO),
    ("R03_25001", "Rs 25,001 needs manager approval (clause 11)", money(25001), {}, REVIEW),
    ("R04_high_flag", "Any HIGH flag goes to a human (10.3)", {"flags": [flag("high")]}, {}, REVIEW),
    ("R05_medium_flag", "Any MEDIUM flag goes to a human (10.3)",
     {"flags": [flag("medium", "validation", "Total mismatch")]}, {}, REVIEW),
    ("R06_low_flag_default", "LOW flags are notes in the default setup (README)",
     {"flags": [flag("low", "validation", "GSTIN not found in registry")]}, {}, AUTO),
    ("R07_low_flag_strict", "With ROUTER_BLOCK_ON_LOW=true a LOW flag blocks auto-approval",
     {"flags": [flag("low", "validation", "GSTIN not found in registry")]}, {"ROUTER_BLOCK_ON_LOW": "true"}, REVIEW),
    ("R08_low_ocr_confidence", "OCR confidence 0.50 is below the 0.75 threshold", {"ocr_confidence": 0.5}, {}, REVIEW),
    ("R09_possible_duplicate", "Possible duplicate goes to a human (3.4)",
     {"duplicates": [{"bill": "a.png", "status": "possible_duplicate"}]}, {}, REVIEW),
    ("R10_not_compliant", "Policy says not compliant, nothing reimbursable",
     {"policy_summary": {"compliant": False, "bills_total": 900, "reimbursable_total": 0}}, {}, REVIEW),
    ("R11_bill_unreadable", "No bill could be read",
     {"receipts": [{"bill": "a.png", "ok": False, "data": None}]}, {}, REVIEW),
    ("R12_high_flag_small_amount", "A HIGH flag on a tiny claim still needs a human",
     {**money(100), "flags": [flag("high", "ocr", "Uploaded file does not look like a bill/receipt")]}, {}, REVIEW),
]


def run_case(case):
    cid, why, over, env, expected = case
    old = {k: os.environ.get(k) for k in {**BASE_ENV, **env}}
    os.environ.update({**BASE_ENV, **env})
    try:
        st = clean_state(**over)
        route = router_node(st)["route"]
        _, reasons = auto_approve_check(st)
        return {"id": cid, "why": why, "expected": expected, "actual": route,
                "passed": route == expected, "reasons": reasons, "error": None}
    except Exception as exc:  # a crash is a failed case, not a stopped run
        return {"id": cid, "why": why, "expected": expected, "actual": "crash",
                "passed": False, "reasons": [], "error": f"{type(exc).__name__}: {exc}"}
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-accuracy", type=float, default=0.0)
    args = parser.parse_args()

    results = [run_case(c) for c in CASES]

    print(f"\n{'case':30} {'expected':14} {'actual':14} result")
    print("-" * 66)
    for r in results:
        print(f"{r['id']:30} {r['expected']:14} {r['actual']:14} {'PASS' if r['passed'] else 'FAIL'}")

    passed = sum(1 for r in results if r["passed"])
    accuracy = passed / len(results)
    unsafe = sum(1 for r in results if r["expected"] == REVIEW and r["actual"] == AUTO)
    needless = sum(1 for r in results if r["expected"] == AUTO and r["actual"] == REVIEW)
    print(f"\nPassed {passed}/{len(results)}   accuracy {accuracy:.0%}")
    print(f"Wrongly auto-approved (unsafe): {unsafe}   Needless human reviews: {needless}")

    failures = [r for r in results if not r["passed"]]
    if failures:
        print("\n=== Failures ===")
        for r in failures:
            print(f"\n{r['id']}: {r['why']}")
            print(f"  expected {r['expected']}, got {r['actual']}")
            if r["error"]:
                print(f"  CRASH: {r['error']}")
            for reason in r["reasons"]:
                print(f"  router reason -> {reason}")

    return 0 if accuracy >= args.min_accuracy else 1


if __name__ == "__main__":
    raise SystemExit(main())