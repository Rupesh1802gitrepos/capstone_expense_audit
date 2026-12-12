"""1. OCR agent: bill image/PDF -> validated ReceiptExtraction (Pydantic), with retry.

Usage as a LangGraph node:
    graph.add_node("ocr", ocr_node)

Usage standalone:
    result = extract_receipt("bill.jpg")
"""
from __future__ import annotations

import json
import logging
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from expense_audit.config import get_settings
from expense_audit.schemas.receipt import ReceiptExtraction
from expense_audit.state import ClaimState, Flag
from expense_audit.utils.documents import load_document

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert at reading Indian bills, invoices and receipts \
(GST tax invoices, restaurant bills, hotel folios, cab/flight tickets, fuel slips).

Extract the fields EXACTLY as printed. Rules:
- Never invent values. If a field is not printed or not readable, use null.
- Amounts are plain numbers without currency symbols or commas (e.g. 1250.50).
- invoice_date in YYYY-MM-DD. Indian bills are day-first (05/03/2026 = 5 March 2026).
- vendor_gstin is the SELLER's 15-character GSTIN. Copy it character by character.
- tax: split into cgst / sgst / igst / cess amounts (amounts, not percentages).
- discount: total discount on the bill as a positive number; round_off: the round-off line as printed (negative if it reduces the amount). Use null if not printed. Do not put them only in notes.
- total_amount is the final grand total payable (after tax, discounts and round-off).
- If there are several pages, they belong to the same bill; combine them.
- If the image is not a bill at all, set is_receipt=false.
- document_status: check the WHOLE image, including faint/diagonal watermarks, rubber stamps, \
headers, footers and margins, for words like SAMPLE, SPECIMEN, NOT VALID FOR PAYMENT, TEST, VOID, \
CANCELLED, REFUNDED, DUPLICATE, COPY, REPRINT, PROFORMA, QUOTATION, ESTIMATE. Pick the matching \
status and copy the exact text into document_status_evidence. Use original only if none is present.
- confidence: your honest 0-1 estimate that all fields are read correctly. \
Lower it for blur, cut-off edges, handwriting or overwritten numbers, and list those \
fields in low_confidence_fields.
- Always give your answer by calling the ReceiptExtraction tool."""


@dataclass
class OCRResult:
    bill: str
    ok: bool
    data: Optional[ReceiptExtraction] = None
    attempts: int = 0
    errors: list[str] = field(default_factory=list)

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "bill": self.bill,
            "ok": self.ok,
            "data": self.data.model_dump(mode="json") if self.data else None,
            "attempts": self.attempts,
            "error": self.errors[-1] if (self.errors and not self.ok) else None,
        }


def _raw_text(raw: Any) -> str:
    """Best-effort text of what the model returned, to show it back on retry."""
    if raw is None:
        return ""
    tool_calls = getattr(raw, "tool_calls", None)
    if tool_calls:
        return json.dumps(tool_calls[0].get("args", {}), default=str)[:3000]
    content = getattr(raw, "content", raw)
    return (content if isinstance(content, str) else json.dumps(content, default=str))[:3000]


def extract_receipt(
    source: str | Path | bytes,
    filename: str | None = None,
    llm: BaseChatModel | None = None,
    max_retries: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> OCRResult:
    """Read one bill. Retries when the LLM output fails Pydantic validation or the API errors."""
    s = get_settings()
    max_retries = s.ocr_max_retries if max_retries is None else max_retries
    bill_name = filename or (Path(source).name if isinstance(source, (str, Path)) else "upload")
    result = OCRResult(bill=bill_name, ok=False)

    try:
        pages = load_document(source, filename=filename, max_pdf_pages=s.ocr_max_pdf_pages)
    except Exception as e:  # noqa: BLE001 - bad file is a user error, not a crash
        result.errors.append(f"file error: {e}")
        return result

    if llm is None:
        from expense_audit.llm import get_vision_llm

        llm = get_vision_llm()
    with warnings.catch_warnings():
        # Newer Claude models (Opus 5.5 / Sonnet 5.5) don't allow *forced* tool calls, so LangChain
        # warns. Harmless here: the prompt tells the model to call the tool, and if it doesn't,
        # our retry loop below asks again.
        warnings.filterwarnings("ignore", message=".*forced tool calling.*")
        structured = llm.with_structured_output(ReceiptExtraction, include_raw=True)

    content: list[dict[str, Any]] = [
        {"type": "text", "text": f"Extract the bill data from this document ({len(pages)} page(s))."}
    ]
    content += [{"type": "image_url", "image_url": {"url": p.data_url}} for p in pages]
    messages: list[BaseMessage] = [SystemMessage(SYSTEM_PROMPT), HumanMessage(content=content)]

    for attempt in range(1, max_retries + 2):  # 1 try + max_retries retries
        result.attempts = attempt
        try:
            out = structured.invoke(messages)
        except Exception as e:  # noqa: BLE001 - API/network error: back off and retry
            msg = f"attempt {attempt}: LLM call failed: {type(e).__name__}: {e}"
            log.warning(msg)
            result.errors.append(msg)
            status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
            if status in (400, 401, 403, 404, 422):
                break  # bad request / bad key / wrong model: retrying will not help
            if attempt <= max_retries:
                sleep(min(2 ** attempt, 20))
            continue

        parsed = out.get("parsed") if isinstance(out, dict) else out
        if isinstance(parsed, ReceiptExtraction):
            result.ok, result.data = True, parsed
            return result

        err = out.get("parsing_error") if isinstance(out, dict) else None
        msg = f"attempt {attempt}: output failed validation: {err or 'no structured output returned'}"
        log.warning(msg)
        result.errors.append(msg)
        # Show the model its own answer + the exact error, and ask for a fix.
        messages = messages[:2] + [
            HumanMessage(
                "Your previous answer was rejected by the schema validator.\n"
                f"Your answer: {_raw_text(out.get('raw') if isinstance(out, dict) else None)}\n"
                f"Validation error: {err}\n"
                "Look at the bill again and return a corrected answer that fits the schema."
            )
        ]

    return result


def _flags_for(r: OCRResult, min_conf: float) -> list[Flag]:
    if not r.ok:
        return [Flag(source="ocr", severity="high", bill=r.bill,
                     message=f"Could not read bill after {r.attempts} attempt(s): {r.errors[-1] if r.errors else 'unknown'}")]
    d = r.data
    assert d is not None
    flags: list[Flag] = []
    if not d.is_receipt:
        flags.append(Flag(source="ocr", severity="high", bill=r.bill, message="Uploaded file does not look like a bill/receipt"))
        return flags
    if d.document_status.value != "original":
        ev = f" ({d.document_status_evidence})" if d.document_status_evidence else ""
        flags.append(Flag(source="ocr", severity="high", bill=r.bill,
                          message=f"Bill is marked {d.document_status.value.upper()}{ev}; not a valid original bill"))
    if d.total_amount is None:
        flags.append(Flag(source="ocr", severity="high", bill=r.bill, message="Grand total not readable on bill"))
    if d.confidence < min_conf:
        flags.append(Flag(source="ocr", severity="medium", bill=r.bill,
                          message=f"Low OCR confidence {d.confidence:.2f} (< {min_conf})"))
    if d.low_confidence_fields:
        flags.append(Flag(source="ocr", severity="low", bill=r.bill,
                          message="Unclear fields: " + ", ".join(d.low_confidence_fields)))
    return flags


def make_ocr_node(llm: BaseChatModel | None = None) -> Callable[[ClaimState], dict[str, Any]]:
    """Build the LangGraph node. Pass an llm to override (e.g. in tests)."""

    def ocr_node(state: ClaimState) -> dict[str, Any]:
        s = get_settings()
        bills = state.get("bills") or []
        if not bills:
            return {"receipts": [], "ocr_confidence": None,
                    "flags": [Flag(source="ocr", severity="high", bill=None, message="No bills uploaded")]}

        if llm is None:
            from expense_audit.llm import get_vision_llm

            model = get_vision_llm()  # one client for all bills of this claim
        else:
            model = llm
        receipts, flags, confs = [], [], []
        for b in bills:
            if "content" in b:
                src, name = b["content"], b.get("filename")
            else:
                src, name = b["path"], b.get("filename")
            r = extract_receipt(src, filename=name, llm=model)
            receipts.append(r.to_state_dict())
            flags += _flags_for(r, s.ocr_min_confidence)
            confs.append(r.data.confidence if r.ok and r.data else 0.0)

        return {"receipts": receipts, "ocr_confidence": min(confs), "flags": flags}

    return ocr_node


def ocr_node(state: ClaimState) -> dict[str, Any]:
    """Default node using the LLM from .env (LLM_PROVIDER / OCR_MODEL)."""
    return make_ocr_node()(state)
