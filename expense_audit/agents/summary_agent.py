"""4. Summary agent: one short, clear summary of the claim for the reviewer (LLM).

Runs after Duplicate || Policy have both finished. Reads bills, validations, duplicates,
policy results and all flags, and writes `claim_summary`:

    ClaimSummary
      summary_text    3-5 plain sentences for the reviewer           (LLM)
      key_reasons     [reason, clause, source, severity]              (LLM, from the flags only)
      reviewer_hint   approve | approve_partial | reject              (LLM suggestion for the human)
      recommendation  approve | human_review                          (Python, same rule as the Router)
      risk_score      0-100                                           (Python, from flag severities)

Numbers and the route come from Python so they are stable and explainable; the LLM only writes
words. The assistant never rejects a claim (policy 10.4), so "reject" exists only as a hint for
the human reviewer. SUMMARY_USE_LLM=false (or no API key) -> a template summary, same fields.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable, Literal, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from expense_audit.agents.router import auto_approve_check
from expense_audit.config import Settings, get_settings
from expense_audit.llm import structured as structured_output
from expense_audit.state import ClaimState, Flag

log = logging.getLogger(__name__)
Severity = Literal["low", "medium", "high"]
_SEV_ORDER = {"high": 0, "medium": 1, "low": 2}
_SEV_POINTS = {"high": 35, "medium": 12, "low": 2}


class KeyReason(BaseModel):
    reason: str = Field(..., description="One short line, with bill name and amount where useful")
    clause: Optional[str] = Field(None, description="Policy clause from the flag, e.g. '3.1' or '3.4'")
    source: str = Field(..., description="Agent that raised it: ocr, validation, duplicate, policy")
    severity: Severity


class SummaryDraft(BaseModel):
    """What the LLM writes."""
    summary_text: str = Field(..., description="3-5 plain sentences for the reviewer: what was claimed, main "
                                               "problems with clause numbers, reimbursable amount")
    key_reasons: list[KeyReason] = Field(default_factory=list, description="Most important findings, max 5, "
                                                                           "most severe first, only from the flags")
    reviewer_hint: Literal["approve", "approve_partial", "reject"] = Field(
        ..., description="Suggestion for the human reviewer")


class ClaimSummary(SummaryDraft):
    recommendation: Literal["approve", "human_review"]
    risk_score: int = Field(..., ge=0, le=100)
    risk_level: Literal["low", "medium", "high"]
    written_by: Literal["llm", "template"]


SYSTEM_PROMPT = """You write the reviewer summary for an expense-claim audit system (Zenith Technologies, \
policy HR-FIN-EXP-001). Several agents already checked the claim: OCR, Validation (maths, GST, dates), \
Duplicate (clause 3.4) and Policy (limits and rules, with clause numbers).

Write for a busy manager in simple English:
- summary_text: 3 to 5 sentences. What was claimed (vendor, amount), the main problems with clause numbers, \
and how much is reimbursable. No markdown.
- key_reasons: at most 5, most severe first. Use ONLY the findings given; do not invent problems or clauses. \
Skip low-severity notes unless nothing else exists.
- reviewer_hint: approve (clean), approve_partial (only part reimbursable, e.g. over a limit), or reject \
(personal, not covered, duplicate/altered bill). This is only a hint; the system never rejects (10.4)."""


# ------------------------------------------------------------------ python facts
def risk_score(state: ClaimState, s: Settings | None = None) -> tuple[int, str]:
    s = s or get_settings()
    score = sum(_SEV_POINTS[f["severity"]] for f in state.get("flags") or [])
    conf = state.get("ocr_confidence")
    if conf is not None and conf < s.ocr_min_confidence:
        score += 15
    score = min(score, 100)
    return score, "high" if score >= 50 else "medium" if score >= 15 else "low"


def _clause(msg: str) -> Optional[str]:
    return msg[1:msg.index("]")] if msg.startswith("[") and "]" in msg else None


def _headline(f: Flag) -> str:
    """'[3.1] Personal expense: long reason...' -> '2.png: [3.1] Personal expense'."""
    msg = f["message"]
    head = msg.split(": ", 1)[0] if msg.startswith("[") else (msg if len(msg) <= 90 else msg[:87] + "...")
    return f"{f.get('bill') or 'claim'}: {head}"


def sorted_flags(state: ClaimState) -> list[Flag]:
    return sorted(state.get("flags") or [], key=lambda f: _SEV_ORDER[f["severity"]])


def claim_facts(state: ClaimState) -> dict[str, Any]:
    pol = {r["bill"]: r for r in state.get("policy_results") or [] if "category" in r}
    dup = {d["bill"]: d["status"] for d in state.get("duplicates") or []}
    bills = []
    for r in state.get("receipts") or []:
        d = r.get("data") or {}
        p = pol.get(r.get("bill"), {})
        bills.append({"bill": r.get("bill"), "read_ok": r.get("ok"), "vendor": d.get("vendor_name"),
                      "date": d.get("invoice_date"), "total": d.get("total_amount"),
                      "category": p.get("category"), "reimbursable": p.get("reimbursable"),
                      "limit": p.get("limit"), "duplicate_check": dup.get(r.get("bill"))})
    ps = state.get("policy_summary") or {}
    return {"claim_id": state.get("claim_id"), "employee": state.get("employee_name") or state.get("employee_id"),
            "bills": bills, "bills_total": ps.get("bills_total"), "reimbursable_total": ps.get("reimbursable_total"),
            "claimed_amount": ps.get("claimed_amount"), "assumptions": ps.get("assumptions"),
            "findings": [{"severity": f["severity"], "source": f["source"], "bill": f.get("bill"),
                          "message": f["message"]} for f in sorted_flags(state)]}


# ------------------------------------------------------------------ template (no LLM)
def template_draft(state: ClaimState) -> SummaryDraft:
    facts = claim_facts(state)
    flags = sorted_flags(state)
    parts = []
    for b in facts["bills"]:
        if b["read_ok"]:
            cat = f" ({b['category'].replace('_', ' ')})" if b["category"] else ""
            parts.append(f"{b['bill']}: {b['vendor'] or 'unknown vendor'}{cat}, Rs {b['total'] or 0:,.2f}")
        else:
            parts.append(f"{b['bill']}: could not be read")
    text = f"Claim with {len(parts)} bill(s): " + "; ".join(parts) + "."
    serious = [f for f in flags if f["severity"] != "low"]
    if serious:
        text += " Main issues: " + "; ".join(_headline(f) for f in serious[:3]) + "."
    else:
        text += " No blocking issues found."
    if facts["reimbursable_total"] is not None:
        text += (f" Reimbursable Rs {facts['reimbursable_total']:,.2f} of Rs {facts['bills_total'] or 0:,.2f}.")
    reasons = [KeyReason(reason=f"{f.get('bill') or 'claim'}: {f['message'][:200]}", clause=_clause(f["message"]),
                         source=f["source"], severity=f["severity"]) for f in (serious or flags)[:5]]
    highs = {f["source"] for f in flags if f["severity"] == "high"}
    if any(f["severity"] == "high" and (f["source"] == "duplicate" or (_clause(f["message"]) or "") in
                                        ("3.1", "1.3", "7.6", "8.6")) for f in flags):
        hint = "reject"
    elif highs or serious:
        hint = "approve_partial" if (facts["reimbursable_total"] or 0) > 0 else "reject"
    else:
        hint = "approve"
    return SummaryDraft(summary_text=text, key_reasons=reasons, reviewer_hint=hint)


# ------------------------------------------------------------------ LLM
def llm_draft(llm: BaseChatModel, state: ClaimState, retries: int = 2) -> SummaryDraft:
    msgs = [SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content="CLAIM:\n" + json.dumps(claim_facts(state), indent=1, default=str)
                         + "\n\nWrite the summary.")]
    runner = structured_output(llm, SummaryDraft)
    last: Exception | None = None
    for _ in range(retries + 1):
        try:
            out = runner.invoke(msgs)
            return out if isinstance(out, SummaryDraft) else SummaryDraft.model_validate(out)
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"summary LLM failed: {last}")


def make_summary_node(llm: BaseChatModel | None = None, use_llm: Optional[bool] = None
                      ) -> Callable[[ClaimState], dict[str, Any]]:
    cache: dict[str, Any] = {}

    def summary_node(state: ClaimState) -> dict[str, Any]:
        s = get_settings()
        want = s.summary_use_llm if use_llm is None else use_llm
        flags: list[Flag] = []
        draft, by = None, "template"
        if want:
            try:
                model = llm or cache.get("llm")
                if model is None:
                    from expense_audit.llm import get_text_llm

                    model = cache["llm"] = get_text_llm()
                draft, by = llm_draft(model, state), "llm"
            except Exception as e:  # noqa: BLE001
                log.warning("Summary LLM failed, using template: %s", e)
                flags.append(Flag(source="summary", severity="low", bill=None,
                                  message=f"LLM summary failed, template used: {str(e)[:150]}"))
        draft = draft or template_draft(state)
        merged_state = {**state, "flags": [*(state.get("flags") or []), *flags]}
        score, level = risk_score(merged_state, s)
        ok, _ = auto_approve_check(merged_state, s)
        summary = ClaimSummary(**draft.model_dump(), recommendation="approve" if ok else "human_review",
                               risk_score=score, risk_level=level, written_by=by)
        return {"claim_summary": summary.model_dump(), "flags": flags}

    return summary_node


def summary_node(state: ClaimState) -> dict[str, Any]:
    return make_summary_node()(state)
