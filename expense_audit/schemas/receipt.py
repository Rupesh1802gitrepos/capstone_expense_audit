"""Pydantic schema for what the OCR agent extracts from one bill/receipt.

Rule of thumb: the OCR agent only *reads* the bill. It does not judge it.
Math checks (line items vs total), GSTIN registry check, date window and policy
checks belong to the Validation / Audit agents. So here we only enforce
structure and normalise formats, so later agents get clean data.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator

GSTIN_PATTERN = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")

_DATE_FORMATS = (
    "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y",
    "%d %b %Y", "%d %B %Y", "%d-%b-%Y", "%d-%b-%y", "%b %d, %Y", "%B %d, %Y",
)


class ExpenseCategory(str, Enum):
    TRAVEL = "travel"          # flight, train, cab, bus, toll, parking
    LODGING = "lodging"        # hotel, guest house
    MEALS = "meals"            # restaurant, food delivery
    FUEL = "fuel"
    OFFICE_SUPPLIES = "office_supplies"
    COMMUNICATION = "communication"  # mobile, internet
    OTHER = "other"


class DocumentStatus(str, Enum):
    ORIGINAL = "original"              # normal bill, no such marking
    DUPLICATE_COPY = "duplicate_copy"  # "DUPLICATE", "COPY", "REPRINT", "CUSTOMER COPY - DUPLICATE"
    VOID = "void"                      # "VOID"
    CANCELLED = "cancelled"            # "CANCELLED", "CANCELED", "REFUNDED"
    SAMPLE = "sample"                  # "SAMPLE", "SPECIMEN", "NOT VALID FOR PAYMENT", "TEST"
    PROFORMA = "proforma"              # "PROFORMA INVOICE", "QUOTATION", "ESTIMATE"


class LineItem(BaseModel):
    description: str = Field(..., description="Item / service name as printed")
    quantity: Optional[float] = Field(None, ge=0)
    unit_price: Optional[float] = Field(None, ge=0)
    amount: Optional[float] = Field(None, ge=0, description="Line total as printed")
    hsn_sac: Optional[str] = Field(None, description="HSN/SAC code if printed")


class TaxBreakup(BaseModel):
    cgst: Optional[float] = Field(None, ge=0)
    sgst: Optional[float] = Field(None, ge=0)
    igst: Optional[float] = Field(None, ge=0)
    cess: Optional[float] = Field(None, ge=0)
    other_tax: Optional[float] = Field(None, ge=0, description="VAT/service charge taxed etc.")

    @property
    def total(self) -> float:
        return round(sum(v or 0 for v in (self.cgst, self.sgst, self.igst, self.cess, self.other_tax)), 2)


class ReceiptExtraction(BaseModel):
    """Structured data read from a single bill. Use null when a field is not printed."""

    is_receipt: bool = Field(..., description="False if the image is not a bill/invoice/receipt at all")
    document_status: DocumentStatus = Field(
        ...,
        description="original unless the bill shows a watermark/stamp/text like SAMPLE, VOID, CANCELLED, "
        "DUPLICATE/COPY, PROFORMA",
    )
    document_status_evidence: Optional[str] = Field(
        None, description="Exact marking text seen and where (e.g. 'SAMPLE DOCUMENT watermark across centre')"
    )
    vendor_name: Optional[str] = None
    vendor_address: Optional[str] = None
    vendor_gstin: Optional[str] = Field(None, description="15-char GSTIN of the seller, exactly as printed")
    buyer_gstin: Optional[str] = None
    invoice_number: Optional[str] = None
    invoice_date: Optional[date] = Field(None, description="ISO format YYYY-MM-DD")
    currency: str = Field(..., description="ISO 4217 code, e.g. INR, USD. Use INR if no currency is printed")
    line_items: list[LineItem] = Field(default_factory=list)
    discount: Optional[float] = Field(
        None, ge=0, description="Total discount printed on the bill, as a positive number (e.g. 415.45)"
    )
    round_off: Optional[float] = Field(
        None, description="Round-off adjustment as printed; negative if it reduces the amount (e.g. 0.47 or -0.30)"
    )
    subtotal: Optional[float] = Field(None, ge=0, description="Amount before tax")
    tax: TaxBreakup = Field(default_factory=TaxBreakup)
    total_amount: Optional[float] = Field(None, ge=0, description="Grand total payable as printed")
    payment_mode: Optional[str] = Field(None, description="cash / card / UPI / etc.")
    expense_category: ExpenseCategory = Field(..., description="Best matching category; other if unsure")
    confidence: float = Field(..., ge=0, le=1, description="Overall confidence 0-1 that the fields are read correctly")
    low_confidence_fields: list[str] = Field(
        default_factory=list, description="Field names that were blurry, cut off or guessed"
    )
    notes: Optional[str] = Field(None, description="Anything odd: handwritten edits, cut-off total, multiple bills")

    # ---------- normalisers ----------
    @field_validator("vendor_gstin", "buyer_gstin", mode="before")
    @classmethod
    def _clean_gstin(cls, v):
        if v is None:
            return None
        v = re.sub(r"[\s\-]", "", str(v)).upper()
        return v or None

    @field_validator("currency", mode="before")
    @classmethod
    def _clean_currency(cls, v):
        if v is None or str(v).strip() == "":
            return "INR"
        v = str(v).strip().upper()
        aliases = {"RS": "INR", "RS.": "INR", "₹": "INR", "$": "USD", "€": "EUR", "£": "GBP"}
        v = aliases.get(v, v)
        if not re.fullmatch(r"[A-Z]{3}", v):
            raise ValueError(f"currency must be a 3-letter ISO code, got {v!r}")
        return v

    @field_validator("invoice_date", mode="before")
    @classmethod
    def _parse_date(cls, v):
        if v is None or isinstance(v, date):
            return v
        s = str(v).strip()
        if not s:
            return None
        for fmt in _DATE_FORMATS:  # Indian bills are day-first
            try:
                return datetime.strptime(s, fmt).date()
            except ValueError:
                continue
        raise ValueError(f"invoice_date {s!r} is not a recognisable date; return YYYY-MM-DD")

    @field_validator("subtotal", "total_amount", "discount", "round_off", mode="before")
    @classmethod
    def _clean_amount(cls, v):
        if isinstance(v, str):
            s = re.sub(r"[^\d.\-]", "", v.replace(",", ""))
            return float(s) if s else None
        return v

    @model_validator(mode="after")
    def _receipt_needs_total(self):
        if self.is_receipt and self.total_amount is None and "total_amount" not in self.low_confidence_fields:
            raise ValueError(
                "total_amount is missing. Read the grand total from the bill; if it is truly not "
                "visible, set total_amount=null AND add 'total_amount' to low_confidence_fields."
            )
        return self

    # ---------- helpers for later agents ----------
    @property
    def gstin_format_ok(self) -> bool | None:
        return None if self.vendor_gstin is None else bool(GSTIN_PATTERN.match(self.vendor_gstin))
