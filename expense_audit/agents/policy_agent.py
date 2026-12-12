"""3b. Policy agent: does each bill follow the company expense policy? (RAG + LLM judge)

Per bill:
  1. Rules  (policy/rules.py, pure Python): category, city tier, limits from Annexure A,
     prohibited items, missing approvals/documents, period caps (month/day/FY, incl. earlier
     claims from data/claims.db). Numbers are computed here, never by the LLM.
  2. Retrieve: FAISS search over clause chunks of the policy PDF (filtered to the sections of the
     bill's category) + the exact clauses the rules cited.
  3. LLM judge: sees bill + claim form + rule findings + retrieved clauses and returns a Pydantic
     `PolicyJudgement` (compliant, violations[rule, clause, reason, severity], policy_reference).
     It adds judgement findings the rules cannot see (personal use, purpose mismatch, ...).
  4. Merge: rule findings stay; LLM findings are added if they cite a clause the rules did not.
     LLM findings citing a clause that does not exist in the policy are downgraded to low.

Writes `policy_results` (one per bill), `policy_summary` (claim level) and `flags`
(source="policy"). Never rejects: the Router / human reviewer decides (clause 10.4).
Set POLICY_USE_LLM=false to run rules + retrieval only (no API cost).
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Literal, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from expense_audit.claim_form import ClaimForm, parse_claim_form
from expense_audit.config import get_settings
from expense_audit.llm import structured as structured_output
from expense_audit.policy.index import PolicyIndex, load_policy_index_safe
from expense_audit.policy.rules import CATEGORIES, CATEGORY_SECTIONS, BillRuleResult, Ledger, check_bill
from expense_audit.state import ClaimState, Flag
from expense_audit.store.claims_db import ClaimsStore

log = logging.getLogger(__name__)
Severity = Literal["low", "medium", "high"]
_SEV = {"low": 0, "medium": 1, "high": 2}


# ------------------------------------------------------------------ judge output schema
class JudgeViolation(BaseModel):
    rule: str = Field(..., description="Short name of the rule broken, e.g. 'Alcohol not reimbursed'")
    clause: str = Field(..., description="Clause number from the policy context, e.g. '7.6'")
    reason: str = Field(..., description="Why this bill breaks it, quoting bill facts")
    severity: Severity = Field(..., description="high = not reimbursable, medium = partly / needs approval or "
                                                "document, low = note for reviewer")


class PolicyJudgement(BaseModel):
    policy_category: Literal[CATEGORIES] = Field(..., description="Policy category of this bill")  # type: ignore[valid-type]
    is_personal: bool = Field(..., description="True if this looks like a personal (non-business) expense")
    compliant: bool = Field(..., description="True if no medium/high violation applies")
    violations: list[JudgeViolation] = Field(default_factory=list,
                                             description="Violations NOT already listed in rule findings")
    policy_reference: list[str] = Field(default_factory=list, description="Clause numbers you relied on")
    summary: str = Field(..., description="One or two sentences for the human reviewer")


SYSTEM_PROMPT = """You are the policy auditor of an expense-claim system for Zenith Technologies Pvt Ltd \
(policy HR-FIN-EXP-001 v1.0, India, INR).

You get one bill (already read by OCR), the employee's claim form, the findings of a Python rule \
engine, and the policy clauses retrieved for this bill.

Rules for you:
- Use ONLY the policy clauses given. Cite clause numbers exactly as written there (e.g. "7.6", "3.1").
- The rule engine's numbers (limits, caps, city tier, reimbursable amount) are correct. Do not redo \
the maths and do not repeat its findings.
- Add only what the rules could miss: personal / non-business nature, items that are prohibited but \
named differently, purpose that does not fit the category, required details the bill or form lacks.
- Do not invent facts. If something cannot be known from the bill or form, mention it at most as a \
low-severity note.
- You never reject a claim; you report violations with a severity. high = not reimbursable, \
medium = partly reimbursable or needs approval/document, low = note for the reviewer.
- compliant = true only if there is no medium or high violation, counting the rule findings too."""


def _bill_facts(d: dict[str, Any]) -> dict[str, Any]:
    keep = ("vendor_name", "vendor_address", "vendor_gstin", "invoice_number", "invoice_date", "currency",
            "subtotal", "tax", "total_amount", "payment_mode", "expense_category", "document_status", "notes")
    out = {k: d.get(k) for k in keep if d.get(k) not in (None, "", [], {})}
    out["line_items"] = [{k: v for k, v in it.items() if v is not None} for it in d.get("line_items") or []]
    return out


def _form_facts(form: ClaimForm) -> dict[str, Any]:
    f = form.model_dump(mode="json", exclude={"bill_categories", "assumptions"})
    return {k: v for k, v in f.items() if v not in (None, "", [], {})}


def build_judge_messages(d: dict[str, Any], form: ClaimForm, rr: BillRuleResult, clauses: list[Any]) -> list:
    context = "\n\n".join(c.page_content for c in clauses)
    user = (
        f"BILL ({rr.bill}):\n{json.dumps(_bill_facts(d), indent=1, default=str)}\n\n"
        f"CLAIM FORM:\n{json.dumps(_form_facts(form), indent=1, default=str)}\n\n"
        f"RULE ENGINE FINDINGS:\n{json.dumps(rr.as_dict(), indent=1, default=str)}\n\n"
        f"POLICY CLAUSES:\n{context}\n\n"
        "Return your judgement."
    )
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user)]


def _norm_clause(c: str) -> str:
    c = re.sub(r"(?i)^\s*(clause|section|sec\.?)\s*", "", str(c)).strip().strip(".")
    m = re.match(r"^(\d{1,2}(?:\.\d{1,2})?)", c)
    return m.group(1) if m else c


def retrieve_clauses(index: PolicyIndex, d: dict[str, Any], rr: BillRuleResult, k: int) -> list[Any]:
    items = ", ".join(str(i.get("description")) for i in d.get("line_items") or [])
    issues = "; ".join(v.rule for v in rr.violations)
    query = (f"{rr.category.replace('_', ' ')} expense: {d.get('vendor_name') or ''}. Items: {items}. "
             f"{issues}. limits, not reimbursed, documents required")
    found = index.search(query, sections=CATEGORY_SECTIONS.get(rr.category), k=k)
    cited = [index.get_clause(c) for c in rr.clauses]
    out, seen = [], set()
    for doc in cited + found:
        if doc is not None and doc.metadata["clause"] not in seen:
            seen.add(doc.metadata["clause"])
            out.append(doc)
    return out


def judge_bill(llm: BaseChatModel, messages: list, retries: int = 2) -> PolicyJudgement:
    structured = structured_output(llm, PolicyJudgement)  # function calling: works on Claude, Gemini, GPT
    last: Exception | None = None
    for _ in range(retries + 1):
        try:
            out = structured.invoke(messages)
            return out if isinstance(out, PolicyJudgement) else PolicyJudgement.model_validate(out)
        except Exception as e:  # noqa: BLE001 - retried, then reported as a flag
            last = e
    raise RuntimeError(f"policy judge failed: {last}")


def merge(rr: BillRuleResult, j: Optional[PolicyJudgement], index: Optional[PolicyIndex]) -> dict[str, Any]:
    violations = [v.as_dict() for v in rr.violations]
    rule_clauses = {v["clause"] for v in violations}
    reimbursable = rr.reimbursable
    if j:
        if j.is_personal and "3.1" not in rule_clauses:
            j.violations.insert(0, JudgeViolation(rule="Personal expense", clause="3.1", severity="high",
                                                  reason=j.summary))
        for v in j.violations:
            clause = _norm_clause(v.clause)
            if clause in rule_clauses:
                continue
            item = {"rule": v.rule, "clause": clause, "reason": v.reason, "severity": v.severity,
                    "excluded_amount": 0.0, "by": "llm"}
            if index is not None and index.get_clause(clause) is None:
                item["severity"] = "low"
                item["reason"] = f"(cited clause {clause} not found in policy) {v.reason}"
            violations.append(item)
            rule_clauses.add(clause)
            if clause == "3.1" and item["severity"] == "high":
                reimbursable = 0.0
        if j.policy_category != rr.category:
            violations.append({"rule": "Category check", "clause": "1.3", "severity": "low", "excluded_amount": 0.0,
                               "by": "llm", "reason": f"Rules classified the bill as {rr.category} "
                               f"({rr.category_reason}); LLM judge says {j.policy_category}. Limits used: "
                               f"{rr.category}"})
    compliant = not any(_SEV[v["severity"]] >= 1 for v in violations)
    refs = sorted({v["clause"] for v in violations} | {_norm_clause(c) for c in (j.policy_reference if j else [])})
    return {**rr.as_dict(), "violations": violations, "compliant": compliant, "reimbursable": round(reimbursable, 2),
            "policy_reference": refs, "llm_summary": j.summary if j else None}


# ------------------------------------------------------------------ LangGraph node
def make_policy_node(llm: BaseChatModel | None = None, index: PolicyIndex | None = None,
                     use_llm: Optional[bool] = None, store: ClaimsStore | None = None
                     ) -> Callable[[ClaimState], dict[str, Any]]:
    """llm / index / store can be injected (tests). use_llm default: POLICY_USE_LLM."""
    cache: dict[str, Any] = {}

    def policy_node(state: ClaimState) -> dict[str, Any]:
        s = get_settings()
        want_llm = s.policy_use_llm if use_llm is None else use_llm
        form = parse_claim_form(state.get("claim_form"), state.get("employee_name"), s)
        flags: list[Flag] = []

        idx = index or cache.get("index")
        if idx is None:
            try:
                idx, warn = load_policy_index_safe(s)
                cache["index"] = idx
                if warn:
                    flags.append(Flag(source="policy", severity="low", bill=None, message=f"Policy RAG: {warn}"))
            except Exception as e:  # noqa: BLE001
                flags.append(Flag(source="policy", severity="low", bill=None,
                                  message=f"Policy index unavailable, rules only: {e}"))
        judge = llm or cache.get("llm")
        if want_llm and judge is None:
            try:
                from expense_audit.llm import get_text_llm

                judge = cache["llm"] = get_text_llm()
            except Exception as e:  # noqa: BLE001
                want_llm = False
                flags.append(Flag(source="policy", severity="low", bill=None,
                                  message=f"LLM judge unavailable, rules only: {e}"))

        db = store
        if db is None and state.get("employee_id"):
            try:
                db = ClaimsStore()
            except Exception:  # noqa: BLE001
                db = None
        claim_id = state.get("claim_id")
        history = (lambda cat, a, b: db.category_total(state.get("employee_id"), cat, a, b, claim_id)) if db else None
        ledger = Ledger(history)

        results = []
        for rec in state.get("receipts") or []:
            d = rec.get("data")
            if not rec.get("ok") or not d or not d.get("is_receipt", True):
                results.append({"bill": rec.get("bill"), "skipped_reason": "OCR failed or not a bill"})
                continue
            rr = check_bill(d, form, ledger, rec.get("bill"))
            clauses = retrieve_clauses(idx, d, rr, s.policy_top_k) if idx else []
            j = None
            if want_llm and judge is not None:
                try:
                    j = judge_bill(judge, build_judge_messages(d, form, rr, clauses))
                except Exception as e:  # noqa: BLE001
                    flags.append(Flag(source="policy", severity="low", bill=rr.bill,
                                      message=f"LLM judge failed, rule findings only: {e}"))
            res = merge(rr, j, idx)
            res["retrieved_clauses"] = [c.metadata["clause"] for c in clauses]
            res["llm_used"] = j is not None
            results.append(res)
            for v in res["violations"]:
                tag = " (LLM)" if v.get("by") == "llm" else ""
                flags.append(Flag(source="policy", severity=v["severity"], bill=rr.bill,
                                  message=f"[{v['clause']}] {v['rule']}{tag}: {v['reason']}"))

        checked = [r for r in results if "category" in r]
        total = round(sum(r["total"] for r in checked), 2)
        reimb = round(sum(r["reimbursable"] for r in checked), 2)
        if form.claimed_amount is not None and form.claimed_amount > total + s.amount_tolerance:
            flags.append(Flag(source="policy", severity="high", bill=None,
                              message=f"[3.5] Claimed amount Rs {form.claimed_amount:,.2f} is more than the bills' "
                                      f"total Rs {total:,.2f}"))
        summary = {"compliant": all(r["compliant"] for r in checked) and not any(
                       f["severity"] != "low" for f in flags if f["bill"] is None),
                   "bills_total": total, "reimbursable_total": reimb,
                   "claimed_amount": form.claimed_amount, "assumptions": form.assumptions,
                   "claim_form_used": _form_facts(form)}
        return {"policy_results": results, "policy_summary": summary, "flags": flags}

    return policy_node


def policy_node(state: ClaimState) -> dict[str, Any]:
    return make_policy_node()(state)
