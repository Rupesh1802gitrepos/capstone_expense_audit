"""0. Precheck (plain Python, before OCR): don't pay for the same bill twice.

Every bill's SHA-256 file hash is looked up in data/claims.db. If the exact same file was
already read in an earlier claim (or appears twice in this claim), it is NOT sent to OCR,
the policy judge or the summary LLM. It gets a HIGH flag (clause 3.4) naming the earlier
claim and its decision, and is listed in `skipped_bills`.

A changed file (even one edited digit) has a different hash, so it goes through the normal
pipeline, where the Duplicate agent still catches altered copies (same invoice no., image hash).

    START -> precheck -+-> ocr -> ...                              (some bills are new)
                       +-> already_processed -> human_review       (all bills seen before: 0 LLM calls)

SKIP_KNOWN_BILLS=false turns this off.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from expense_audit.config import get_settings
from expense_audit.state import ClaimState, Flag
from expense_audit.store.claims_db import ClaimsStore
from expense_audit.utils.image_hash import read_bytes, sha256


def _name(b: dict[str, Any], i: int) -> str:
    from pathlib import Path

    return b.get("filename") or (Path(b["path"]).name if b.get("path") else f"bill_{i + 1}")


def find_known(bills: list[dict[str, Any]], store: ClaimsStore, claim_id: Optional[str]
               ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split bills into (new, skipped). Skipped entries say where the file was seen before."""
    new, skipped, seen = [], [], {}
    for i, b in enumerate(bills):
        name = _name(b, i)
        try:
            data = b["content"] if "content" in b else read_bytes(b["path"])
        except (OSError, KeyError):
            new.append(b)          # unreadable: let OCR report it
            continue
        h = sha256(data)
        if h in seen:
            skipped.append({"bill": name, "sha256": h, "seen_in_claim": claim_id, "seen_as": seen[h],
                            "status": "same claim", "total_amount": None, "vendor_name": None})
            continue
        row = store.find_file(h, exclude_claim=claim_id)
        if row:
            skipped.append({"bill": name, "sha256": h, "seen_in_claim": row["claim_id"], "seen_as": row["bill"],
                            "status": row.get("decision_status") or "no decision yet",
                            "employee_id": row.get("employee_id"), "total_amount": row.get("total_amount"),
                            "vendor_name": row.get("vendor_name"), "invoice_number": row.get("invoice_number"),
                            "invoice_date": row.get("invoice_date")})
            continue
        seen[h] = name
        new.append(b)
    return new, skipped


def _flag(s: dict[str, Any], employee_id: Optional[str]) -> Flag:
    if s["status"] == "same claim":
        msg = f"[3.4] Same file uploaded twice in this claim (same as '{s['seen_as']}'); processed once"
    else:
        who = ""
        if s.get("employee_id") and employee_id and s["employee_id"] != employee_id:
            who = f", claimed by a different employee ({s['employee_id']})"
        amt = f", Rs {s['total_amount']:,.2f}" if s.get("total_amount") is not None else ""
        msg = (f"[3.4] Exact same file already processed in claim {s['seen_in_claim']} as '{s['seen_as']}' "
               f"({s.get('vendor_name') or 'vendor'}{amt}; decision: {s['status']}){who}. "
               "Not re-read: no AI calls made for this bill")
    return Flag(source="precheck", severity="high", bill=s["bill"], message=msg)


def make_precheck_node(store: ClaimsStore | None = None) -> Callable[[ClaimState], dict[str, Any]]:
    def precheck_node(state: ClaimState) -> dict[str, Any]:
        s = get_settings()
        bills = state.get("bills") or []
        if not s.skip_known_bills or not bills:
            return {"pending_bills": bills, "skipped_bills": []}
        new, skipped = find_known(bills, store or ClaimsStore(), state.get("claim_id"))
        return {"pending_bills": new, "skipped_bills": skipped,
                "flags": [_flag(x, state.get("employee_id")) for x in skipped]}

    return precheck_node


def route_after_precheck(state: ClaimState) -> str:
    bills = state["pending_bills"] if "pending_bills" in state else (state.get("bills") or [])
    return "ocr" if bills else "already_processed"


def already_processed_node(state: ClaimState) -> dict[str, Any]:
    """Every bill was seen before: build the summary from the earlier results, no LLM, go to a human."""
    from expense_audit.agents.summary_agent import KeyReason, risk_score

    skipped = state.get("skipped_bills") or []
    total = round(sum(x.get("total_amount") or 0 for x in skipped), 2)
    parts = [f"{x['bill']} = claim {x['seen_in_claim']} ({x['status']})" for x in skipped]
    text = (f"All {len(skipped)} bill(s) in this claim were already processed earlier: {'; '.join(parts)}. "
            "They were not read again and no AI calls were made. Same bill cannot be claimed twice (3.4).")
    score, level = risk_score(state)
    summary = {"summary_text": text, "reviewer_hint": "reject", "recommendation": "human_review",
               "risk_score": score, "risk_level": level, "written_by": "template",
               "key_reasons": [KeyReason(reason=f["message"][:200], clause="3.4", source="precheck",
                                         severity="high").model_dump() for f in state.get("flags") or []][:5]}
    return {"claim_summary": summary,
            "policy_summary": {"compliant": False, "bills_total": total, "reimbursable_total": 0.0,
                               "claimed_amount": None, "assumptions": []},
            "route": "human_review", "route_reasons": ["All bills already processed in earlier claims (3.4)"]}
