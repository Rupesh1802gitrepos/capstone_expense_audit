"""Run the full pipeline on one claim:
OCR -> Validation -> (Duplicate || Policy) -> Summary -> Router -> auto-approve | human review -> report.

    python -m scripts.run_claim sample_data\\receipts\\2.png
    python -m scripts.run_claim bill1.png bill2.pdf --employee-id E101 --grade L3 --base-city Pune ^
        --trip-start 2026-11-17 --trip-end 2026-11-19 --purpose "Client visit Jaipur" --approvals manager
    python -m scripts.run_claim sample_data\\receipts\\R2.png --employee-id E102   # duplicate of 2.png -> flagged

Every run is a new claim id (unless --claim-id), and its bills are saved in data/claims.db,
so submitting the same bill again is caught by the Duplicate agent. --no-save to skip that.

Human review: if the Router sends the claim to a human, the graph pauses (LangGraph interrupt,
saved in data/checkpoints.db). In a terminal you are asked approve / approve_partial / reject.
Or answer with flags now, or later from another terminal:
    python -m scripts.run_claim sample_data\receipts\2.png --decision reject --comment "Personal clothing (3.1)"
    python -m scripts.run_claim --resume CLI-1a2b3c4d --decision approve_partial --amount 1200 --comment "Cap 7.2"
The report is saved to reports/<claim_id>.json.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run OCR + Validation + Duplicate + Policy on a claim")
    ap.add_argument("files", nargs="*", help="bill images or PDFs")
    ap.add_argument("--provider", choices=["gemini", "openai", "anthropic"], help="override LLM_PROVIDER")
    ap.add_argument("--model", help="override OCR_MODEL")
    ap.add_argument("--claim-id", default=None, help="default: new random id")
    ap.add_argument("--employee-id", default="EMP-DEMO")
    ap.add_argument("--employee-name", default=None)
    g = ap.add_argument_group("claim form (blank = defaults from .env)")
    g.add_argument("--grade", dest="employee_grade", choices=["L1", "L2", "L3", "L4"])
    g.add_argument("--base-city")
    g.add_argument("--expense-city")
    g.add_argument("--trip-start", help="YYYY-MM-DD")
    g.add_argument("--trip-end", help="YYYY-MM-DD")
    g.add_argument("--purpose")
    g.add_argument("--attendees", help="comma separated, incl. you (working meal / client event)")
    g.add_argument("--clients", dest="client_attendees", help="comma separated client guests")
    g.add_argument("--approvals", help="comma separated: manager, dept_head, finance_head, cfo")
    g.add_argument("--documents", help="comma separated: prescription, boarding_pass, ...")
    g.add_argument("--claimed-amount", type=float)
    g.add_argument("--claim-date", help="YYYY-MM-DD (default today)")
    ap.add_argument("--no-save", action="store_true", help="do not store bills in data/claims.db")
    ap.add_argument("--no-policy-llm", action="store_true", help="policy rules + RAG only, no LLM judge")
    ap.add_argument("--json", action="store_true", help="print the full state as JSON")
    r = ap.add_argument_group("human review")
    r.add_argument("--resume", metavar="CLAIM_ID", help="answer a claim that is waiting for review")
    r.add_argument("--decision", choices=["approve", "approve_partial", "reject"])
    r.add_argument("--amount", type=float, help="amount for approve_partial")
    r.add_argument("--comment", help="reason, with clause number (10.4)")
    r.add_argument("--reviewer", default="reviewer", help="reviewer id (cannot be the claimant, 11.2)")
    r.add_argument("--no-prompt", action="store_true", help="do not ask in the terminal; leave the claim waiting")
    args = ap.parse_args(argv)
    if not args.files and not args.resume:
        ap.error("give bill files, or --resume CLAIM_ID")
    return args


def ask_reviewer(payload: dict) -> dict:
    """Terminal prompt for the human reviewer."""
    print("\n===== HUMAN REVIEW NEEDED =====")
    if payload.get("error"):
        print(f"!! {payload['error']}")
    s = payload.get("summary") or {}
    print(s.get("summary_text", ""))
    print(f"Risk {s.get('risk_score')} ({s.get('risk_level')}), suggestion: {s.get('reviewer_hint')}, "
          f"suggested amount Rs {payload.get('suggested_amount', 0):,.2f} of Rs {payload.get('bills_total', 0):,.2f}")
    for k in s.get("key_reasons") or []:
        print(f"  - [{k['severity']}] {k.get('clause') or '-'} {k['reason']}")
    d = ""
    while d not in ("approve", "approve_partial", "reject"):
        d = input("Decision [approve / approve_partial / reject]: ").strip().lower()
    ans = {"decision": d, "reviewer": input("Reviewer id: ").strip() or "reviewer"}
    if d == "approve_partial":
        ans["amount"] = float(input("Amount to approve (Rs): ").strip() or 0)
    ans["comment"] = input("Comment / reason with clause: ").strip()
    return ans


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if args.model:
        os.environ["OCR_MODEL"] = args.model
    if args.no_policy_llm:
        os.environ["POLICY_USE_LLM"] = "false"
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("faiss").setLevel(logging.WARNING)

    from langgraph.types import Command

    from expense_audit.graph import build_graph
    from expense_audit.store.checkpoints import sqlite_checkpointer, thread_config

    graph = build_graph(save_bills=not args.no_save, checkpointer=sqlite_checkpointer())
    if args.resume:
        claim_id = args.resume
        cfg = thread_config(claim_id)
        snap = graph.get_state(cfg)
        if not snap.next:
            sys.exit(f"Claim {claim_id} is not waiting for review (unknown id or already decided).")
        out = {**snap.values, "__interrupt__": [i for t in snap.tasks for i in t.interrupts]}
    else:
        form_keys = ("employee_grade", "base_city", "expense_city", "trip_start", "trip_end", "purpose", "attendees",
                     "client_attendees", "approvals", "documents", "claimed_amount", "claim_date")
        claim_form = {k: getattr(args, k) for k in form_keys if getattr(args, k) not in (None, "")}
        claim_id = args.claim_id or f"CLI-{uuid.uuid4().hex[:8]}"
        cfg = thread_config(claim_id)
        state = {"claim_id": claim_id, "employee_id": args.employee_id, "employee_name": args.employee_name,
                 "claim_form": claim_form, "bills": [{"path": f} for f in args.files]}
        out = graph.invoke(state, cfg)
        print_audit(out)

    # ---- human review (graph paused at interrupt)
    while out.get("__interrupt__"):
        payload = out["__interrupt__"][0].value
        if args.decision:
            answer = {"decision": args.decision, "amount": args.amount, "comment": args.comment,
                      "reviewer": args.reviewer}
            args.decision = None          # use the flags once; ask again only if they were invalid
        elif sys.stdin.isatty() and not args.no_prompt:
            answer = ask_reviewer(payload)
        else:
            print(f"\nClaim {claim_id} is WAITING FOR HUMAN REVIEW. Answer later with:\n"
                  f"  python -m scripts.run_claim --resume {claim_id} --decision reject --comment \"reason (clause)\"")
            return
        out = graph.invoke(Command(resume=answer), cfg)

    if args.json:
        keys = ("receipts", "ocr_confidence", "validations", "duplicates", "policy_results", "policy_summary",
                "claim_summary", "route", "route_reasons", "decision", "flags")
        print(json.dumps({k: out.get(k) for k in keys}, indent=2, default=str))
    d = out.get("decision") or {}
    rep = out.get("report") or {}
    print(f"\n===== DECISION: {str(d.get('status', '-')).upper()} =====")
    print(f"Amount Rs {d.get('amount') or 0:,.2f} | by {d.get('by')} {d.get('reviewer') or ''} | {d.get('comment') or ''}")
    for n in d.get("notes") or []:
        print(f"  note: {n}")
    if rep:
        print(f"Notify {rep['notification']['to']}: {rep['notification']['message']}")
        print(f"Report saved: {rep.get('saved_to')}")


def print_audit(out: dict) -> None:
    print(f"\n===== CLAIM {out.get('claim_id')} =====")
    for r in out.get("policy_results") or []:
        if "category" in r:
            print(f"{r['bill']}: {r['category']} | {r['city']} ({r['city_tier']}) | total Rs {r['total']:,.2f} | "
                  f"reimbursable Rs {r['reimbursable']:,.2f} | limit: {r['limit'] or '-'}")
    for d in out.get("duplicates") or []:
        print(f"{d['bill']}: duplicate check = {d['status']}")
    for sk in out.get("skipped_bills") or []:
        print(f"{sk['bill']}: SKIPPED, already processed in claim {sk['seen_in_claim']} as '{sk['seen_as']}' "
              f"(decision: {sk['status']}); no OCR / AI calls")
    s = out.get("policy_summary") or {}
    if s:
        print(f"Policy: compliant={s['compliant']}  bills Rs {s['bills_total']:,.2f}  "
              f"reimbursable Rs {s['reimbursable_total']:,.2f}")
        for a in s.get("assumptions") or []:
            print(f"  assumption: {a}")

    print("\n===== FLAGS =====")
    for f in out.get("flags") or []:
        print(f"[{f['severity'].upper():6}] {f['source']:10} {f.get('bill') or '-'}: {f['message']}")

    cs = out.get("claim_summary") or {}
    if cs:
        print(f"\n===== SUMMARY ({cs.get('written_by')}) =====\n{cs.get('summary_text')}")
        print(f"Risk score {cs.get('risk_score')} ({cs.get('risk_level')}) | recommendation: "
              f"{cs.get('recommendation')} | reviewer hint: {cs.get('reviewer_hint')}")
    print(f"Router: {out.get('route')} <- " + "; ".join(out.get("route_reasons") or []))


if __name__ == "__main__":
    main()
