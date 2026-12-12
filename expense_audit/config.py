"""Central settings, read from environment / .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash",
    "openai": "gpt-5.4-mini",
    "anthropic": "claude-sonnet-5-5",
}


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    ocr_model: str
    ocr_max_retries: int
    ocr_min_confidence: float
    ocr_max_pdf_pages: int
    # ---- 2. Validation agent ----
    amount_tolerance: float = 1.0          # rupees; rounding / round-off allowance in maths checks
    max_bill_age_days: int = 90            # older bills get a flag
    gstin_required_above: float = 200.0    # bills above this total with no GSTIN get a flag


def get_settings() -> Settings:
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"LLM_PROVIDER must be one of {list(DEFAULT_MODELS)}, got {provider!r}")
    return Settings(
        llm_provider=provider,
        ocr_model=os.getenv("OCR_MODEL", "").strip() or DEFAULT_MODELS[provider],
        ocr_max_retries=int(os.getenv("OCR_MAX_RETRIES", "3")),
        ocr_min_confidence=float(os.getenv("OCR_MIN_CONFIDENCE", "0.75")),
        ocr_max_pdf_pages=int(os.getenv("OCR_MAX_PDF_PAGES", "5")),
        amount_tolerance=float(os.getenv("VALIDATION_AMOUNT_TOLERANCE", "1.0")),
        max_bill_age_days=int(os.getenv("VALIDATION_MAX_BILL_AGE_DAYS", "90")),
        gstin_required_above=float(os.getenv("VALIDATION_GSTIN_REQUIRED_ABOVE", "200")),
    )
