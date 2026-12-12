"""Claim form: what the employee fills in next to the bills (Streamlit form / CLI flags).

The policy needs facts that are not printed on a bill: grade, base city, trip dates,
business purpose, attendees, approvals. Empty fields get defaults from .env
(CLAIM_DEFAULT_GRADE=L2, CLAIM_DEFAULT_BASE_CITY=Bengaluru) and every default used is
recorded in `assumptions`, so the reviewer can see what was guessed.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from expense_audit.config import Settings, get_settings

Grade = Literal["L1", "L2", "L3", "L4"]
APPROVAL_KINDS = ("manager", "dept_head", "finance_head", "cfo")


class ClaimForm(BaseModel):
    employee_name: Optional[str] = None
    employee_grade: Grade = "L2"
    base_city: str = "Bengaluru"
    expense_city: Optional[str] = Field(None, description="City where the expenses happened (blank = read from bill / base city)")
    trip_start: Optional[date] = None
    trip_end: Optional[date] = None
    purpose: Optional[str] = None
    attendees: list[str] = Field(default_factory=list, description="Everyone at a working meal / client event, incl. claimant")
    client_attendees: list[str] = Field(default_factory=list, description="Client guests (name, company) at an entertainment event")
    approvals: list[str] = Field(default_factory=list, description="Prior written approvals held: manager, dept_head, finance_head, cfo")
    documents: list[str] = Field(default_factory=list, description="Extra documents attached: prescription, boarding_pass, ...")
    claimed_amount: Optional[float] = Field(None, ge=0)
    claim_date: Optional[date] = None
    bill_categories: dict[str, str] = Field(default_factory=dict, description="Optional per-bill category chosen by the employee")
    assumptions: list[str] = Field(default_factory=list)

    @field_validator("employee_grade", mode="before")
    @classmethod
    def _grade(cls, v):
        return str(v).strip().upper() if v else v

    @field_validator("approvals", "documents", mode="before")
    @classmethod
    def _lower_list(cls, v):
        if isinstance(v, str):
            v = [x for x in v.replace(";", ",").split(",")]
        return [str(x).strip().lower().replace(" ", "_") for x in (v or []) if str(x).strip()]

    @field_validator("attendees", "client_attendees", mode="before")
    @classmethod
    def _split_people(cls, v):
        if isinstance(v, str):
            v = v.replace(";", ",").split(",")
        return [str(x).strip() for x in (v or []) if str(x).strip()]

    # ---------- helpers ----------
    @property
    def on_trip(self) -> bool:
        return self.trip_start is not None or self.trip_end is not None

    def trip_covers(self, d: date | None) -> bool:
        if d is None or not self.on_trip:
            return False
        start = self.trip_start or self.trip_end
        end = self.trip_end or self.trip_start
        return start <= d <= end

    @property
    def trip_nights(self) -> Optional[int]:
        if self.trip_start and self.trip_end and self.trip_end > self.trip_start:
            return (self.trip_end - self.trip_start).days
        return None

    def has_approval(self, kind: str) -> bool:
        return kind in self.approvals


def parse_claim_form(raw: dict[str, Any] | None, employee_name: str | None = None,
                     s: Settings | None = None) -> ClaimForm:
    """Fill defaults for empty fields and remember which ones were assumed."""
    s = s or get_settings()
    raw = {k: v for k, v in (raw or {}).items() if v not in (None, "", [], {})}
    assumptions: list[str] = []
    if "employee_grade" not in raw:
        raw["employee_grade"] = s.default_grade
        assumptions.append(f"Grade not given, assumed {s.default_grade}")
    if "base_city" not in raw:
        raw["base_city"] = s.default_base_city
        assumptions.append(f"Base city not given, assumed {s.default_base_city}")
    if employee_name and "employee_name" not in raw:
        raw["employee_name"] = employee_name
    form = ClaimForm(**raw)
    form.assumptions = assumptions + form.assumptions
    return form
