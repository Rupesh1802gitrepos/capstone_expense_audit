"""Offline evaluation of the risk score (summary agent). No LLM, no API cost.

Run from the project root:
    python evals/run_risk_eval.py
    python evals/run_risk_eval.py --min-accuracy 0.9   (exit code 1 if lower; useful for CI)

Expected values are worked out by hand from the documented scoring rule (README):
HIGH flag 35 points, MEDIUM 12, LOW 2, plus 15 if OCR confidence is below the
threshold, capped at 100. Level: 50 or more is high, 15 or more is medium, else low.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from expense_audit.agents.summary_agent import risk_score  # noqa: E402

SETTINGS = SimpleNamespace(ocr_min_confidence=0.75)  # fixed, so the result never depends on .env


def flags(*severities):
    return [{"severity": s, "source": "test", "message": "test flag", "bill": "a.png"} for s in severities]


# (id, why, flags, ocr_confidence, expected_score, expected_level)
CASES = [
    ("K01_no_flags", "Nothing wrong", [], 0.95, 0, "low"),
    ("K02_one_low", "One LOW flag = 2 points", flags("low"), 0.95, 2, "low"),
    ("K03_one_medium", "One MEDIUM flag = 12 points, still below 15", flags("medium"), 0.95, 12, "low"),
    ("K04_two_medium", "24 points crosses the medium band", flags("medium", "medium"), 0.95, 24, "medium"),
    ("K05_one_high", "One HIGH flag = 35 points", flags("high"), 0.95, 35, "medium"),
    ("K06_two_high", "70 points is high risk", flags("high", "high"), 0.95, 70, "high"),
    ("K07_low_confidence_only", "Low OCR confidence alone adds 15 (exactly the medium boundary)", [], 0.5, 15, "medium"),
    ("K08_high_plus_low_confidence", "35 + 15 = 50, exactly the high boundary", flags("high"), 0.5, 50, "high"),
    ("K09_confidence_at_threshold", "Confidence exactly 0.75 adds nothing", [], 0.75, 0, "low"),
    ("K10_confidence_missing", "No confidence value adds nothing", flags("low"), None, 2, "low"),
    ("K11_score_is_capped", "Three HIGH flags would be 105, capped at 100", flags("high", "high", "high"), 0.95, 100, "high"),
    ("K12_mixed_flags", "high + medium + low = 49, just under the high boundary", flags("high", "medium", "low"), 0.95, 49, "medium"),
]


def run_case(case):
    cid, why, fl, conf, want_score, want_level = case
    try:
        score, level = risk_score({"flags": fl, "ocr_confidence": conf}, SETTINGS)
        ok = (score, level) == (want_score, want_level)
        return {"id": cid, "why": why, "want": (want_score, want_level), "got": (score, level),
                "passed": ok, "error": None}
    except Exception as exc:  # a crash is a failed case, not a stopped run
        return {"id": cid, "why": why, "want": (want_score, want_level), "got": None,
                "passed": False, "error": f"{type(exc).__name__}: {exc}"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-accuracy", type=float, default=0.0)
    args = parser.parse_args()

    results = [run_case(c) for c in CASES]

    print(f"\n{'case':32} {'expected':14} {'actual':14} result")
    print("-" * 68)
    for r in results:
        want = f"{r['want'][0]} {r['want'][1]}"
        got = f"{r['got'][0]} {r['got'][1]}" if r["got"] else "crash"
        print(f"{r['id']:32} {want:14} {got:14} {'PASS' if r['passed'] else 'FAIL'}")

    passed = sum(1 for r in results if r["passed"])
    accuracy = passed / len(results)
    print(f"\nPassed {passed}/{len(results)}   accuracy {accuracy:.0%}")

    for r in results:
        if not r["passed"]:
            print(f"\nFAIL {r['id']}: {r['why']}")
            print(f"  expected {r['want']}, got {r['got']}")
            if r["error"]:
                print(f"  CRASH: {r['error']}")

    return 0 if accuracy >= args.min_accuracy else 1


if __name__ == "__main__":
    raise SystemExit(main())