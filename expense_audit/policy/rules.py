"""Deterministic policy rules (no LLM): category, limits and prohibited items.

Numbers come from the policy PDF (HR-FIN-EXP-001 v1.0, Annexure A and Sections 3-8).
Numeric limits are checked here in Python because an LLM is not reliable at maths.
The LLM judge (policy_agent.py) then reviews the bill with the retrieved clauses and
these findings, and can add judgement-based violations (personal use, purpose, ...).

Policy rule: the assistant never rejects (clause 10.4). Over-limit amounts are capped,
not rejected (clause 3.5). So every finding here is a *flag* with a severity:
  high   = not reimbursable at all (personal, not covered, alcohol, duplicate copy ...)
  medium = partly reimbursable / needs a document or approval (over limit, missing approval)
  low    = information for the reviewer (assumption made, detail missing)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Optional

from expense_audit.claim_form import ClaimForm
from expense_audit.policy.cities import canonical_city, city_tier, find_city_in_text, same_city

POLICY_ID = "HR-FIN-EXP-001 v1.0"
POLICY_EFFECTIVE = date(2026, 11, 1)

# ------------------------------------------------------------------ limits (INR)
TELECOM_MONTHLY = 1500.0                       # 4.2, internet + mobile together
MEDICAL_ANNUAL = 25000.0                       # 5.3, per financial year (Apr-Mar)
CAB_LIMITS = {"local": 1500.0, "airport": 2500.0, "international": 4000.0}   # 6.5
LATE_NIGHT_COMMUTE = 1200.0                    # 6.6
HOTEL_NIGHTLY = {                              # 6.7, excluding taxes
    "L1": {"tier1": 3500, "tier2": 1800, "tier3": 1200, "international": 9000},
    "L2": {"tier1": 4500, "tier2": 2000, "tier3": 1500, "international": 9000},
    "L3": {"tier1": 6000, "tier2": 3000, "tier3": 2200, "international": 12000},
    "L4": {"tier1": 8000, "tier2": 4500, "tier3": 3500, "international": 16000},
}
MEALS_DAILY = {"tier1": 1500.0, "tier2": 1200.0, "tier3": 1000.0, "international": 4000.0}  # 7.2
WORKING_MEAL_PER_HEAD = 800.0                  # 7.4
SERVICE_CHARGE_MAX = 0.10                      # 7.3
CLIENT_PER_HEAD = 3000.0                       # 8.3
CLIENT_MANAGER_APPROVAL_ABOVE = 5000.0         # 8.2
CLIENT_DEPT_HEAD_APPROVAL_ABOVE = 25000.0      # 8.2

# policy category -> sections whose clauses are relevant (used to filter RAG retrieval)
CATEGORIES = ("internet_mobile", "medical", "flight", "cab", "hotel", "rail_bus", "meals",
              "client_entertainment", "not_covered")
CATEGORY_SECTIONS = {
    "internet_mobile": ["3", "4", "9"], "medical": ["3", "5", "9"], "flight": ["3", "6", "9"],
    "cab": ["3", "6", "9"], "hotel": ["3", "6", "9"], "rail_bus": ["3", "6", "9"],
    "meals": ["3", "7", "9"], "client_entertainment": ["3", "8", "9"], "not_covered": ["1", "3", "13"],
}

# ------------------------------------------------------------------ keywords
def _kw(*words: str) -> re.Pattern:
    return re.compile(r"\b(" + "|".join(words) + r")\b", re.I)


KW = {
    "medical": _kw("pharmacy", "chemist", "medical", "medicos?", "hospital", "clinic", "diagnostics?", "pathology",
                   "laboratory", "lab", "doctor", "dr", "consultation", "apollo", "medplus", "1mg", "netmeds",
                   "tablets?", "capsules?", "syrup", "x-?ray", "mri", "ct scan", "blood test"),
    "flight": _kw("indigo", "air india", "vistara", "spicejet", "akasa", "airlines?", "airways", "flight",
                  "boarding pass", "pnr", "e-?ticket"),
    "rail_bus": _kw("irctc", "railways?", "train", "redbus", "bus ticket", "volvo", "ksrtc", "msrtc", "rsrtc",
                    "metro"),
    "cab": _kw("uber", "ola", "rapido", "taxi", "cab", "meru", "blusmart", "auto ?rickshaw", "ride", "trip fare",
               "pickup", "drop"),
    "hotel": _kw("hotel", "inn", "resort", "lodge", "guest ?house", "oyo", "room tariff", "room charges?",
                 "room rent", "stay", "check-?in", "check-?out", "suites?"),
    "internet_mobile": _kw("airtel", "jio", "vodafone", "vi", "bsnl", "mtnl", "act fibernet", "hathway",
                           "broadband", "postpaid", "prepaid", "recharge", "internet", "fibre", "fiber", "mobile bill"),
    "meals": _kw("restaurant", "swiggy", "zomato", "cafe", "café", "dhaba", "food", "kitchen", "biryani",
                 "pizza", "burger", "thali", "meal", "dining", "eatery", "bakery", "sweets"),
    "fuel": _kw("petrol", "diesel", "fuel", "indian oil", "iocl", "hpcl", "bpcl", "bharat petroleum",
                "hindustan petroleum", "shell", "cng", "filling station", "petroleum"),
}
PERSONAL_KW = {
    "clothing / fashion": _kw("sarees?", "sari", "lehenga", "kurtis?", "garments?", "apparel", "clothing",
                              "textiles?", "fashion", "boutique", "jewell?ery", "footwear", "shoes", "readymade"),
    "sightseeing / leisure": _kw("museum", "palace", "fort", "monument", "zoo", "amusement", "water park",
                                 "cinema", "movie", "multiplex", "pvr", "inox", "entry ticket", "sightseeing",
                                 "tour package", "spa", "salon", "gym"),
    "groceries / household": _kw("grocery", "groceries", "supermarket", "kirana", "vegetables", "household"),
}
PERSONAL_HSN = re.compile(r"^(50|51|52|53|54|55|56|58|60|61|62|63|64|71)")  # textiles, apparel, footwear, jewellery
ALCOHOL_TOBACCO = _kw("beer", "wine", "whisky", "whiskey", "vodka", "rum", "gin", "scotch", "brandy", "tequila",
                      "liquor", "alcohol", "cocktails?", "pints?", "breezer", "kingfisher", "budweiser", "heineken",
                      "cigarettes?", "cigar", "tobacco", "hookah", "sheesha", "gutkha", "pan masala")
AIRPORT = _kw("airport", "terminal", "t1", "t2", "t3", "kia", "igi", "csmia")
SERVICE_CHARGE = _kw("service charge", "service chg", "tip", "tips", "gratuity")
TELECOM_EXCLUDED = _kw("netflix", "prime video", "amazon prime", "hotstar", "disney", "sonyliv", "zee5", "ott",
                       "late fee", "late payment", "reconnection", "handset", "router purchase", "device emi", "emi")
MEDICAL_EXCLUDED = _kw("vitamins?", "supplements?", "protein", "tonic", "cosmetic", "spa", "gym", "wellness")
MEDICAL_HOSPITAL = _kw("admission", "ward", "icu", "inpatient", "ipd", "discharge")
FLIGHT_BAD = _kw("business class", "first class", "upgrade", "lounge", "seat selection", "in-?flight shopping")
HOTEL_EXCLUDED = _kw("mini ?bar", "minibar", "movies?", "pay tv", "entertainment", "spa", "laundry")
CLIENT_EVENT = _kw("client (dinner|lunch|breakfast|meal|meeting|entertainment|event)", "entertain(ing|ment)?",
                   "hosted", "hosting")
ROOM_ITEM = _kw("room", "tariff", "night", "accommodation", "stay", "lodging")


# ------------------------------------------------------------------ results
@dataclass
class RuleViolation:
    rule: str
    clause: str
    reason: str
    severity: str                   # low | medium | high
    excluded_amount: float = 0.0    # part of the bill that is not reimbursable because of this rule

    def as_dict(self) -> dict[str, Any]:
        return {"rule": self.rule, "clause": self.clause, "reason": self.reason, "severity": self.severity,
                "excluded_amount": round(self.excluded_amount, 2), "by": "rules"}


@dataclass
class BillRuleResult:
    bill: Optional[str]
    category: str
    category_reason: str
    personal_hint: Optional[str]
    city: Optional[str]
    city_tier: str
    bill_date: Optional[date]
    total: float
    limit: Optional[str] = None
    reimbursable: float = 0.0
    violations: list[RuleViolation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def add(self, rule: str, clause: str, reason: str, severity: str, excluded: float = 0.0) -> None:
        self.violations.append(RuleViolation(rule, clause, reason, severity, excluded))

    @property
    def clauses(self) -> list[str]:
        return sorted({v.clause for v in self.violations}, key=_clause_key)

    def as_dict(self) -> dict[str, Any]:
        return {"bill": self.bill, "category": self.category, "category_reason": self.category_reason,
                "personal_hint": self.personal_hint, "city": self.city, "city_tier": self.city_tier,
                "bill_date": self.bill_date.isoformat() if self.bill_date else None, "total": self.total,
                "limit": self.limit, "reimbursable": round(self.reimbursable, 2),
                "violations": [v.as_dict() for v in self.violations], "notes": self.notes}


def _clause_key(c: str) -> tuple:
    return tuple(int(x) if x.isdigit() else 999 for x in re.split(r"[.\s]", c) if x)


# ------------------------------------------------------------------ claim ledger (caps across bills)
History = Callable[[str, date, date], float]   # (category, start, end) -> amount already claimed earlier


class Ledger:
    """Running totals for period caps: telecom per month, meals per day, medical per FY.
    Includes earlier claims (from the SQLite claims store) when `history` is given."""

    def __init__(self, history: Optional[History] = None):
        self.history = history
        self._items: list[tuple[str, date, float]] = []

    def used(self, category: str, start: date, end: date) -> float:
        earlier = self.history(category, start, end) if self.history else 0.0
        now = sum(a for c, d, a in self._items if c == category and start <= d <= end)
        return round(earlier + now, 2)

    def add(self, category: str, d: date, amount: float) -> None:
        self._items.append((category, d, amount))


def month_range(d: date) -> tuple[date, date]:
    nxt = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return date(d.year, d.month, 1), date.fromordinal(nxt.toordinal() - 1)


def fy_range(d: date) -> tuple[date, date]:
    y = d.year if d.month >= 4 else d.year - 1
    return date(y, 4, 1), date(y + 1, 3, 31)


# ------------------------------------------------------------------ helpers
def _text(d: dict[str, Any]) -> str:
    """Vendor name + line items + OCR notes. The address is left out on purpose: street names like
    'Fort', 'Palace Road' or 'Medical College Road' would mislead the keyword rules."""
    items = " ; ".join(str(i.get("description") or "") for i in d.get("line_items") or [])
    return f"{d.get('vendor_name') or ''} | {items} | {d.get('notes') or ''}"


def _items_matching(d: dict[str, Any], pat: re.Pattern) -> list[tuple[str, float]]:
    return [(str(i.get("description")), float(i.get("amount") or 0)) for i in d.get("line_items") or []
            if pat.search(str(i.get("description") or ""))]


def _date(v: Any) -> Optional[date]:
    if not v:
        return None
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


def _rs(x: float) -> str:
    return f"Rs {x:,.2f}"


STRONG_PERSONAL = ("clothing / fashion", "groceries / household")


def personal_hint(d: dict[str, Any], strong_only: bool = False) -> Optional[str]:
    """Clothing / groceries are personal whatever else the bill says (strong). Sightseeing words
    ('palace', 'fort', 'spa') are weak: 'Taj Palace Hotel' is a hotel, so they only count when no
    business category matched."""
    text = _text(d)
    for label, pat in PERSONAL_KW.items():
        if strong_only and label not in STRONG_PERSONAL:
            continue
        if pat.search(text):
            return label
    if any(PERSONAL_HSN.match(str(i.get("hsn_sac") or "")) for i in d.get("line_items") or []):
        return "clothing / fashion"
    return None


def classify(d: dict[str, Any], form: ClaimForm | None = None, bill: str | None = None) -> tuple[str, str]:
    """Return (policy category, why). Order matters: most specific first."""
    if form and bill and form.bill_categories.get(bill) in CATEGORIES:
        return form.bill_categories[bill], "chosen by employee in claim form"
    text = _text(d)
    ocr_cat = str(d.get("expense_category") or "other")
    hint = personal_hint(d, strong_only=True)
    if hint:
        return "not_covered", f"looks like {hint}"
    if KW["fuel"].search(text) or ocr_cat == "fuel":
        return "not_covered", "fuel / own vehicle is not a category in the policy"
    for cat in ("medical", "flight", "rail_bus", "hotel", "internet_mobile", "cab"):
        m = KW[cat].search(text)
        if m:
            return cat, f"keyword '{m.group(0)}'"
    hint = personal_hint(d)
    if hint:
        return "not_covered", f"looks like {hint}"
    if KW["meals"].search(text) or ocr_cat == "meals":
        if form and (form.client_attendees or CLIENT_EVENT.search(form.purpose or "")):
            return "client_entertainment", "meal with client guests (claim form)"
        return "meals", "restaurant / food bill"
    mapping = {"lodging": "hotel", "communication": "internet_mobile", "travel": "cab"}
    if ocr_cat in mapping:
        return mapping[ocr_cat], f"OCR category '{ocr_cat}'"
    return "not_covered", f"OCR category '{ocr_cat}' is not one of the five policy categories"


# ------------------------------------------------------------------ main check
def check_bill(d: dict[str, Any], form: ClaimForm, ledger: Ledger, bill: str | None = None) -> BillRuleResult:
    category, why = classify(d, form, bill)
    total = float(d.get("total_amount") or 0)
    currency = (d.get("currency") or "INR").upper()
    international = currency != "INR"
    bill_city = canonical_city(form.expense_city) or find_city_in_text(d.get("vendor_address"))
    city = bill_city or canonical_city(form.base_city)
    tier = city_tier(city, international)
    bdate = _date(d.get("invoice_date"))

    r = BillRuleResult(bill=bill, category=category, category_reason=why, personal_hint=personal_hint(d) if category == "not_covered" else None,
                       city=city, city_tier=tier, bill_date=bdate, total=total)
    if not bill_city:
        r.notes.append(f"City not found on bill; used base city {city}")
    in_base_city = same_city(city, form.base_city) and not international
    on_trip = form.trip_covers(bdate) or (form.on_trip and bdate is None)

    if bdate and bdate < POLICY_EFFECTIVE:
        r.add("Policy effective date", "Effective date",
              f"Bill dated {bdate} is before the policy effective date {POLICY_EFFECTIVE}; "
              f"{POLICY_ID} rules applied anyway", "low")

    excluded = 0.0
    cap: Optional[float] = None   # max reimbursable for this bill after limits

    # ---- prohibited items in any bill
    bad = _items_matching(d, ALCOHOL_TOBACCO)
    if bad:
        amt = sum(a for _, a in bad)
        clause = "8.6" if category == "client_entertainment" else "7.6"
        r.add("Alcohol and tobacco never reimbursed", clause,
              f"Items {', '.join(n for n, _ in bad)} ({_rs(amt)}) are alcohol/tobacco", "high", amt)
        excluded += amt

    # ---- category rules
    if category == "not_covered":
        if r.personal_hint:
            r.add("Personal expense", "3.1",
                  f"Bill from {d.get('vendor_name') or 'vendor'} looks like a personal purchase ({r.personal_hint}); "
                  "personal expenses are never reimbursed", "high", total)
        if not form.has_approval("finance_head"):
            r.add("Outside the five policy categories", "1.3",
                  f"{why.capitalize()}; an expense outside internet/mobile, medical, travel, meals and client "
                  "entertainment needs Finance Head written approval before it is incurred", "high",
                  0 if r.personal_hint else total)
        cap = 0.0 if (r.personal_hint or not form.has_approval("finance_head")) else None

    elif category == "internet_mobile":
        ex = _items_matching(d, TELECOM_EXCLUDED)
        if ex:
            amt = sum(a for _, a in ex)
            r.add("Telecom items not covered", "4.5",
                  f"{', '.join(n for n, _ in ex)} ({_rs(amt)}) not covered (OTT, late fee, handset/EMI)", "medium", amt)
            excluded += amt
        if bdate:
            s, e = month_range(bdate)
            used = ledger.used(category, s, e)
            left = max(TELECOM_MONTHLY - used, 0.0)
            r.limit = f"{_rs(TELECOM_MONTHLY)} per month, internet + mobile together"
            if total - excluded > left:
                r.add("Monthly internet + mobile limit", "4.2",
                      f"{bdate:%B %Y}: already {_rs(used)} claimed, this bill {_rs(total - excluded)}; limit "
                      f"{_rs(TELECOM_MONTHLY)} so only {_rs(left)} is reimbursable", "medium")
                cap = left
        # 4.4 (bill in claimant's name) is left to the LLM judge / reviewer: OCR does not read the customer name.

    elif category == "medical":
        ex = _items_matching(d, MEDICAL_EXCLUDED)
        if ex:
            amt = sum(a for _, a in ex)
            r.add("Medical items not covered", "5.7",
                  f"{', '.join(n for n, _ in ex)} ({_rs(amt)}): vitamins/supplements/wellness not covered "
                  "unless prescribed for a diagnosed condition", "medium", amt)
            excluded += amt
        if "prescription" not in form.documents:
            r.add("Prescription required", "5.5",
                  "Medicines and tests need a prescription from a registered doctor; none attached", "medium")
        if MEDICAL_HOSPITAL.search(_text(d)):
            r.add("Hospitalisation", "5.4",
                  "Looks like a hospital stay: only the part not paid by insurance, with settlement letter and HR "
                  "approval", "medium")
        if bdate:
            s, e = fy_range(bdate)
            used = ledger.used(category, s, e)
            left = max(MEDICAL_ANNUAL - used, 0.0)
            r.limit = f"{_rs(MEDICAL_ANNUAL)} per financial year (outpatient)"
            if total - excluded > left:
                r.add("Annual medical limit", "5.3",
                      f"FY {s.year}-{str(e.year)[2:]}: already {_rs(used)} claimed; only {_rs(left)} left", "medium")
                cap = left

    elif category == "cab":
        text = _text(d)
        kind = "international" if international else ("airport" if AIRPORT.search(text) else "local")
        limit = CAB_LIMITS[kind]
        r.limit = f"{_rs(limit)} per ride ({kind})"
        if in_base_city and not on_trip:
            r.add("Daily commute", "6.6",
                  f"Ride in base city {city} outside a trip: home-office commute is not reimbursed (only approved "
                  f"late-night rides up to {_rs(LATE_NIGHT_COMMUTE)}). Reviewer to confirm it was a business ride",
                  "low")
        if total - excluded > limit:
            r.add("Cab ride limit", "6.5", f"Fare {_rs(total)} is above the {kind} ride limit {_rs(limit)}; "
                  f"capped at {_rs(limit)}", "medium")
            cap = limit
        if not form.purpose:
            r.add("Business purpose missing", "9", "Cab claims need the business purpose in the claim form", "low")

    elif category == "hotel":
        nights = form.trip_nights
        room_items = _items_matching(d, ROOM_ITEM)
        if not nights:
            q = sum(float(i.get("quantity") or 0) for i in d.get("line_items") or []
                    if ROOM_ITEM.search(str(i.get("description") or "")))
            nights = int(q) if q >= 1 else None
        if not nights:
            nights = 1
            r.notes.append("Number of nights not found; assumed 1")
        room = sum(a for _, a in room_items) or float(d.get("subtotal") or total)
        limit = HOTEL_NIGHTLY[form.employee_grade][tier] * nights
        r.limit = (f"{_rs(HOTEL_NIGHTLY[form.employee_grade][tier])} per night excl. tax "
                   f"(grade {form.employee_grade}, {tier}) x {nights} night(s)")
        ex = _items_matching(d, HOTEL_EXCLUDED)
        if ex:
            amt = sum(a for _, a in ex)
            r.add("Hotel extras not reimbursed", "6.10",
                  f"{', '.join(n for n, _ in ex)} ({_rs(amt)}): mini-bar / entertainment not reimbursed", "medium", amt)
            excluded += amt
        if room > limit:
            r.add("Hotel nightly limit", "6.7",
                  f"Room charges {_rs(room)} for {nights} night(s) = {_rs(room / nights)}/night, above the "
                  f"{_rs(HOTEL_NIGHTLY[form.employee_grade][tier])} limit for grade {form.employee_grade} in "
                  f"{city} ({tier}); excess {_rs(room - limit)} not reimbursed", "medium", room - limit)
            excluded += room - limit
        if not d.get("vendor_gstin") and not international:
            r.add("Hotel GSTIN missing", "6.9", "Hotel invoice in India must show the vendor GSTIN", "medium")
        if in_base_city:
            r.add("Hotel in base city", "6.7", f"Hotel stay in base city {city}: only stays on approved travel "
                  "are reimbursed", "medium")

    elif category == "flight":
        bad_items = FLIGHT_BAD.search(_text(d))
        if bad_items:
            if form.has_approval("cfo"):
                r.add("Economy class only", "6.10", f"'{bad_items.group(0)}' found: upgrades, lounge and business "
                      "class require CFO approval before booking (CFO approval recorded)", "medium")
            else:
                matched = _items_matching(d, FLIGHT_BAD)
                amt = sum(a for _, a in matched)
                is_premium_cabin = bool(re.search(r"\b(business|first)\s+class\b", bad_items.group(0), re.I))
                if is_premium_cabin or amt <= 0:
                    excl = max(total - excluded, 0.0)
                    cap = 0.0
                else:
                    excl = amt
                    excluded += amt
                clause = "6.4" if is_premium_cabin and international else "6.10"
                r.add("Economy class only", clause, f"'{bad_items.group(0)}' found: upgrades, lounge and business "
                      "class are not reimbursed without CFO approval before booking", "high", excl)
        if "boarding_pass" not in form.documents:
            r.add("Boarding pass missing", "6.9", "Flights need the e-ticket and boarding pass", "low")

    elif category in ("meals", "client_entertainment"):
        sc = _items_matching(d, SERVICE_CHARGE)
        base = float(d.get("subtotal") or 0) or max(total - sum(a for _, a in sc), 0)
        if sc and base:
            amt = sum(a for _, a in sc)
            if amt > SERVICE_CHARGE_MAX * base + 0.5:
                over = amt - SERVICE_CHARGE_MAX * base
                r.add("Service charge / tip above 10%", "7.3",
                      f"Service charge {_rs(amt)} is {amt / base:.0%} of {_rs(base)}; only 10% allowed", "medium", over)
                excluded += over

        if category == "client_entertainment":
            heads = len(form.attendees) or (len(form.client_attendees) + 1 if form.client_attendees else 0)
            if not heads:
                r.add("Attendee list missing", "8.4", "Client entertainment needs the list of attendees with client "
                      "name, company and designation", "medium")
                heads = 1
            limit = CLIENT_PER_HEAD * heads
            r.limit = f"{_rs(CLIENT_PER_HEAD)} per head x {heads}"
            if total - excluded > limit:
                r.add("Client entertainment per-head limit", "8.3",
                      f"{_rs(total - excluded)} for {heads} people = {_rs((total - excluded) / heads)}/head; limit "
                      f"{_rs(CLIENT_PER_HEAD)}", "medium")
                cap = limit
            if total > CLIENT_DEPT_HEAD_APPROVAL_ABOVE and not form.has_approval("dept_head"):
                r.add("Department Head approval", "8.2", f"Event total {_rs(total)} above "
                      f"{_rs(CLIENT_DEPT_HEAD_APPROVAL_ABOVE)} needs Department Head approval before the event", "medium")
            elif total > CLIENT_MANAGER_APPROVAL_ABOVE and not form.has_approval("manager"):
                r.add("Manager approval", "8.2", f"Event total {_rs(total)} above "
                      f"{_rs(CLIENT_MANAGER_APPROVAL_ABOVE)} needs manager approval before the event", "medium")
            if form.client_attendees and form.attendees and \
                    len(form.attendees) - len(form.client_attendees) > len(form.client_attendees):
                r.add("More employees than clients", "8.3", "Company employees should not outnumber client guests "
                      "unless approved", "low")
        else:
            working_meal = len(form.attendees) >= 2
            if working_meal:
                heads = len(form.attendees)
                limit = WORKING_MEAL_PER_HEAD * heads
                r.limit = f"{_rs(WORKING_MEAL_PER_HEAD)} per head x {heads} (working meal)"
                if total - excluded > limit:
                    r.add("Working meal per-head limit", "7.4",
                          f"{_rs(total - excluded)} for {heads} people; limit {_rs(limit)}", "medium")
                    cap = limit
            elif in_base_city and not on_trip:
                r.add("Meal in base city", "7.6",
                      f"Meal in base city {city} without travel: only working meals with colleagues (7.4) are "
                      "reimbursed", "high", total)
                cap = 0.0
            elif bdate:
                limit = MEALS_DAILY[tier]
                used = ledger.used("meals", bdate, bdate)
                left = max(limit - used, 0.0)
                r.limit = f"{_rs(limit)} per day ({tier}, all meals together)"
                if total - excluded > left:
                    r.add("Daily meal limit", "7.2",
                          f"{bdate}: meals already {_rs(used)} + this bill {_rs(total - excluded)} > daily limit "
                          f"{_rs(limit)} for {city} ({tier}); only {_rs(left)} reimbursable", "medium")
                    cap = left

    # ---- outstation travel approval (6.1)
    if category in ("flight", "hotel", "rail_bus") or (category in ("cab", "meals") and on_trip and not in_base_city):
        if international:
            missing = [a for a in ("dept_head", "finance_head") if not form.has_approval(a)]
            if missing:
                r.add("Prior international travel approval", "6.1",
                      f"International travel needs Department Head and Finance Head approval before booking "
                      f"(missing: {', '.join(missing)})", "medium")
        elif not form.has_approval("manager"):
            r.add("Prior travel approval", "6.1", "Outstation travel needs the reporting manager's approval before "
                  "booking; none recorded in the claim form", "low")

    # ---- reimbursable amount
    amount = max(total - excluded, 0.0)
    if cap is not None:
        amount = min(amount, cap)
    r.reimbursable = round(amount, 2)
    if bdate and category in ("internet_mobile", "medical", "meals"):
        ledger.add(category, bdate, r.reimbursable)
    return r
