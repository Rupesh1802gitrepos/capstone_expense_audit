"""Central settings, read from environment / .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(p: str | Path) -> Path:
    """Relative paths in .env are relative to the project folder, not the current directory."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p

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
    # ---- claim form defaults (used when the form leaves them empty) ----
    default_grade: str = "L2"
    default_base_city: str = "Bengaluru"
    # ---- 3a. Duplicate agent ----
    claims_db_path: str = "data/claims.db"
    duplicate_image_max_distance: int = 10  # bits (of 256) between image hashes to call two bills "same picture"
    duplicate_save: bool = True             # store checked bills in SQLite for future claims
    skip_known_bills: bool = True           # exact same file seen before -> no OCR / LLM calls for it
    # ---- 3b. Policy agent ----
    policy_pdf: str = "Expense_Reimbursement_Policy.pdf"
    faiss_index_dir: str = "faiss_index"
    embeddings_provider: str = "fastembed"  # fastembed | hash | openai | gemini
    embeddings_model: str = ""
    policy_use_llm: bool = True
    policy_model: str = ""                  # blank = same provider/model as OCR
    policy_top_k: int = 6
    # ---- 4. Summary agent / 5. Router / review ----
    summary_use_llm: bool = True
    auto_approve_limit: float = 25000.0     # Section 11: clean claims up to this amount auto-approve
    router_block_on_low: bool = False       # True = even low flags send the claim to a human
    checkpoint_db: str = "data/checkpoints.db"
    reports_dir: str = "reports"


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
        default_grade=os.getenv("CLAIM_DEFAULT_GRADE", "L2").strip().upper() or "L2",
        default_base_city=os.getenv("CLAIM_DEFAULT_BASE_CITY", "Bengaluru").strip() or "Bengaluru",
        claims_db_path=os.getenv("CLAIMS_DB_PATH", "data/claims.db").strip() or "data/claims.db",
        duplicate_image_max_distance=int(os.getenv("DUPLICATE_IMAGE_MAX_DISTANCE", "10")),
        duplicate_save=_bool(os.getenv("DUPLICATE_SAVE", "true")),
        skip_known_bills=_bool(os.getenv("SKIP_KNOWN_BILLS", "true")),
        policy_pdf=os.getenv("POLICY_PDF", "Expense_Reimbursement_Policy.pdf").strip() or "Expense_Reimbursement_Policy.pdf",
        faiss_index_dir=os.getenv("FAISS_INDEX_DIR", "faiss_index").strip() or "faiss_index",
        embeddings_provider=os.getenv("EMBEDDINGS_PROVIDER", "fastembed").strip().lower() or "fastembed",
        embeddings_model=os.getenv("EMBEDDINGS_MODEL", "").strip(),
        policy_use_llm=_bool(os.getenv("POLICY_USE_LLM", "true")),
        policy_model=os.getenv("POLICY_MODEL", "").strip(),
        policy_top_k=int(os.getenv("POLICY_TOP_K", "6")),
        summary_use_llm=_bool(os.getenv("SUMMARY_USE_LLM", "true")),
        auto_approve_limit=float(os.getenv("AUTO_APPROVE_LIMIT", "25000")),
        router_block_on_low=_bool(os.getenv("ROUTER_BLOCK_ON_LOW", "false")),
        checkpoint_db=os.getenv("CHECKPOINT_DB", "data/checkpoints.db").strip() or "data/checkpoints.db",
        reports_dir=os.getenv("REPORTS_DIR", "reports").strip() or "reports",
    )


def _bool(v: str | None) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "y", "on")
