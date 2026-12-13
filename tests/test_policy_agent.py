"""Offline tests for the Policy agent: rules, FAISS clause index (hash embeddings) and a fake LLM judge.

Bills copy the sample data: Ruby Saree House (clothing), ZaikaDash meal in Jaipur, Airtel + Jio in one
month, Uber ride, Indian Oil fuel.
"""
from __future__ import annotations

import json
from datetime import date

import pytest
from langchain_core.runnables import RunnableLambda

from expense_audit.agents.policy_agent import PolicyJudgement, make_policy_node, merge
from expense_audit.claim_form import parse_claim_form
from expense_audit.config import PROJECT_ROOT
from expense_audit.policy.cities import city_tier, find_city_in_text
from expense_audit.policy.index import chunk_policy, load_policy_index
from expense_audit.policy.rules import Ledger, check_bill, classify
from expense_audit.store.claims_db import ClaimsStore

PDF = PROJECT_ROOT / "Expense_Reimbursement_Policy.pdf"
pytestmark = pytest.mark.skipif(not PDF.exists(), reason="policy PDF not in project folder")


def bill(**over):
    d = {"is_receipt": True, "document_status": "original", "currency": "INR", "vendor_name": "Swiggy",
         "vendor_address": "Indiranagar, Bengaluru 560038", "invoice_number": "SW-1", "invoice_date": "2026-11-18",
         "line_items": [{"description": "Veg Thali", "quantity": 1, "unit_price": 380, "amount": 380}],
         "subtotal": 380.0, "tax": {"cgst": 9.5, "sgst": 9.5}, "total_amount": 399.0, "expense_category": "meals",
         "confidence": 0.95}
    d.update(over)
    return d


SAREE = bill(vendor_name="Ruby Saree House Private Limited", vendor_address="Gopinath Marg, Jaipur 302001",
             vendor_gstin="08AANCR5893G1ZP", invoice_number="5971-2627", invoice_date="2026-10-23",
             line_items=[{"description": "R-3524", "quantity": 1, "amount": 3390, "hsn_sac": "540710"},
                         {"description": "R-3519", "quantity": 1, "amount": 2545, "hsn_sac": "540710"}],
             subtotal=5520.02, tax={"cgst": 137.99, "sgst": 137.99}, total_amount=5796.0, expense_category="other")
JAIPUR_MEAL = bill(vendor_name="Pizza Junction", vendor_address="Main market, Jaipur 302001",
                   line_items=[{"description": "Chocolate Shake", "amount": 140},
                               {"description": "Veg Fried Rice", "amount": 150}],
                   subtotal=310.0, tax={"cgst": 7.75, "sgst": 7.75}, total_amount=325.5)
AIRTEL = bill(vendor_name="Airtel", vendor_address="Bengaluru", invoice_date="2026-11-05", expense_category="communication",
              line_items=[{"description": "Postpaid plan", "amount": 749}], subtotal=749, total_amount=883.82)
JIO = bill(vendor_name="JIO FIBRE", vendor_address="Bengaluru", invoice_date="2026-11-10", expense_category="communication",
           line_items=[{"description": "Fiber monthly plan", "amount": 899}, {"description": "Router rental",
                                                                             "amount": 100}],
           subtotal=999, total_amount=1078.82)
UBER = bill(vendor_name="Uber", vendor_address="Bengaluru", expense_category="travel",
            line_items=[{"description": "Trip fare: Koramangala to Kempegowda Airport T1", "amount": 2100}],
            subtotal=None, tax={}, total_amount=2100.0)
FUEL = bill(vendor_name="Indian Oil", vendor_address="Pune", expense_category="fuel",
            line_items=[{"description": "Petrol", "quantity": 22, "amount": 2316}], total_amount=2316.0)


def form(**kw):
    return parse_claim_form(kw)


def flags_of(out, severity=None):
    return [f["message"] for f in out["flags"] if severity is None or f["severity"] == severity]


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    from expense_audit.policy.index import HashEmbeddings

    return load_policy_index(PDF, tmp_path_factory.mktemp("fi"), HashEmbeddings(), "hash-1024")


# ---------------------------------------------------------------- claim form
def test_claim_form_defaults_recorded():
    f = form()
    assert (f.employee_grade, f.base_city) == ("L2", "Bengaluru")
    assert f.assumptions == ["Grade not given, assumed L2", "Base city not given, assumed Bengaluru"]
    f = form(employee_grade="l3", base_city="Jaipur", approvals="Manager, finance head", attendees="A; B")
    assert f.assumptions == [] and f.employee_grade == "L3"
    assert f.approvals == ["manager", "finance_head"] and f.attendees == ["A", "B"]


def test_city_tiers():
    assert city_tier("Bangalore") == "tier1" and city_tier("Gurugram") == "tier1"
    assert city_tier("Jaipur") == "tier2" and city_tier("Udaipur") == "tier3"
    assert city_tier("Jaipur", international=True) == "international"
    assert find_city_in_text("Main market, Jaipur 302001") == "Jaipur"
    assert find_city_in_text("Sector 5, Navi Mumbai") == "Mumbai"


# ---------------------------------------------------------------- PDF chunks + FAISS
def test_policy_chunks_by_clause():
    docs = {d.metadata["clause"]: d for d in chunk_policy(PDF)}
    assert {"header", "1.3", "3.1", "4.2", "6.5", "6.7", "7.6", "8.6", "9.0", "11.0", "Annexure A"} <= set(docs)
    assert "₹16,000" in docs["6.7"].page_content           # hotel table stays with its clause
    assert "Airport transfer" in docs["6.5"].page_content
    assert docs["7.6"].metadata == {"clause": "7.6", "section": "7", "section_title": "Meals", "page": 5}
    assert not any("Page " in d.page_content and " of 7" in d.page_content for d in docs.values())


def test_faiss_search_finds_right_clause(index):
    hits = [d.metadata["clause"] for d in index.search("alcohol beer tobacco not reimbursed meals", ["3", "7"], k=4)]
    assert "7.6" in hits
    hits = [d.metadata["clause"] for d in index.search("hotel nightly limit grade tier excluding taxes", ["6"], k=3)]
    assert "6.7" in hits
    assert all(d.metadata["section"] in ("3", "7") for d in index.search("anything", ["3", "7"], k=5))
    assert index.get_clause("3.4").metadata["page"] == 2 and index.get_clause("99.1") is None


def test_index_saved_and_reloaded(tmp_path):
    from expense_audit.policy.index import HashEmbeddings

    d = tmp_path / "fi"
    load_policy_index(PDF, d, HashEmbeddings(), "hash-1024")
    meta = json.loads((d / "meta.json").read_text())
    assert meta["embeddings"] == "hash-1024" and meta["chunks"] > 60
    assert (d / "index.faiss").exists()
    again = load_policy_index(PDF, d, HashEmbeddings(), "hash-1024")
    assert again.get_clause("7.6") is not None


# ---------------------------------------------------------------- rules
@pytest.mark.parametrize("data,cat", [(SAREE, "not_covered"), (FUEL, "not_covered"), (UBER, "cab"),
                                      (AIRTEL, "internet_mobile"), (JAIPUR_MEAL, "meals"),
                                      (bill(vendor_name="Apollo Pharmacy", expense_category="other"), "medical"),
                                      (bill(vendor_name="Hotel Clarks Amer", expense_category="lodging"), "hotel")])
def test_classify(data, cat):
    assert classify(data, form())[0] == cat


def test_client_guests_make_meal_client_entertainment():
    assert classify(JAIPUR_MEAL, form(client_attendees=["R. Mehta, Acme"]))[0] == "client_entertainment"
    assert classify(JAIPUR_MEAL, form(purpose="Client visit Jaipur"))[0] == "meals"


def test_saree_is_personal_and_not_covered():
    r = check_bill(SAREE, form(), Ledger(), "2.png")
    clauses = {v.clause: v.severity for v in r.violations}
    assert clauses["3.1"] == "high" and clauses["1.3"] == "high"
    assert clauses["Effective date"] == "low"          # bill is from before 1 Nov 2026
    assert r.reimbursable == 0 and r.city_tier == "tier2"


def test_fuel_not_a_policy_category():
    r = check_bill(FUEL, form(), Ledger())
    assert [v.clause for v in r.violations] == ["1.3"] and r.reimbursable == 0
    r = check_bill(FUEL, form(approvals=["finance_head"]), Ledger())
    assert r.violations == [] and r.reimbursable == 2316.0


def test_meal_in_base_city_vs_on_trip():
    r = check_bill(JAIPUR_MEAL, form(base_city="Jaipur"), Ledger())
    assert [(v.clause, v.severity) for v in r.violations] == [("7.6", "high")] and r.reimbursable == 0
    r = check_bill(JAIPUR_MEAL, form(trip_start="2026-11-17", trip_end="2026-11-19", approvals=["manager"]), Ledger())
    assert r.violations == [] and r.reimbursable == 325.5 and r.limit.startswith("Rs 1,200.00 per day")


def test_daily_meal_cap_across_bills():
    f = form(trip_start="2026-11-17", trip_end="2026-11-19", approvals=["manager"])
    led = Ledger()
    check_bill(bill(vendor_address="Jaipur", total_amount=900.0), f, led)
    r = check_bill(bill(vendor_address="Jaipur", total_amount=500.0), f, led)
    assert [v.clause for v in r.violations] == ["7.2"] and r.reimbursable == 300.0


def test_alcohol_removed_from_meal():
    data = bill(vendor_address="Jaipur", line_items=[{"description": "Paneer Tikka", "amount": 300},
                                                      {"description": "Kingfisher Beer 650ml", "amount": 250}],
                total_amount=550.0)
    r = check_bill(data, form(trip_start="2026-11-18", approvals=["manager"]), Ledger())
    assert ("7.6", "high") in [(v.clause, v.severity) for v in r.violations] and r.reimbursable == 300.0


def test_telecom_monthly_cap_airtel_plus_jio():
    led, f = Ledger(), form()
    a = check_bill(AIRTEL, f, led)
    j = check_bill(JIO, f, led)
    assert a.violations == [] and a.reimbursable == 883.82
    assert [v.clause for v in j.violations] == ["4.2"] and j.reimbursable == pytest.approx(616.18)


def test_telecom_cap_uses_earlier_claims_from_store():
    store = ClaimsStore(":memory:")
    store.save_bill({"claim_id": "OLD", "employee_id": "E1", "bill": "nov.png", "category": "internet_mobile",
                     "invoice_date": "2026-11-02", "total_amount": 1400.0})
    led = Ledger(lambda c, a, b: store.category_total("E1", c, a, b, "NEW"))
    r = check_bill(AIRTEL, form(), led)
    assert r.reimbursable == 100.0 and "already Rs 1,400.00" in r.violations[0].reason


def test_cab_airport_limit():
    r = check_bill(UBER, form(purpose="Client meeting"), Ledger())
    assert r.limit == "Rs 2,500.00 per ride (airport)"
    assert "6.5" not in [v.clause for v in r.violations]
    r = check_bill(bill(**{**UBER, "total_amount": 2900.0}), form(purpose="x", trip_start="2026-11-18"), Ledger())
    assert "6.5" in [v.clause for v in r.violations] and r.reimbursable == 2500.0


def test_hotel_nightly_limit_by_grade_and_tier():
    hotel = bill(vendor_name="Hotel Sea View", vendor_address="Colaba, Mumbai", vendor_gstin="27AAPFU0939F1ZV",
                 expense_category="lodging", line_items=[{"description": "Room tariff", "quantity": 2, "amount": 11000},
                                                          {"description": "Mini bar", "amount": 600}],
                 subtotal=11600, tax={"cgst": 696, "sgst": 696}, total_amount=12992.0)
    f = form(employee_grade="L2", trip_start="2026-11-16", trip_end="2026-11-18", approvals=["manager"])
    r = check_bill(hotel, f, Ledger())
    by = {v.clause: v for v in r.violations}
    assert by["6.7"].excluded_amount == 2000.0          # 2 nights x 4500 = 9000 vs 11000
    assert by["6.10"].excluded_amount == 600.0
    assert r.reimbursable == 12992.0 - 2600.0
    assert not [v for v in check_bill(hotel, form(employee_grade="L4", trip_start="2026-11-16",
                                                  trip_end="2026-11-18", approvals=["manager"]),
                                      Ledger()).violations if v.clause == "6.7"]


def test_client_entertainment_rules():
    data = bill(vendor_address="Pune", total_amount=9600.0)
    f = form(client_attendees=["A, Acme", "B, Acme"], attendees=["Me", "A", "B"], purpose="Client dinner")
    r = check_bill(data, f, Ledger())
    clauses = [v.clause for v in r.violations]
    assert "8.3" in clauses and "8.2" in clauses and r.reimbursable == 9000.0


def test_working_meal_per_head():
    r = check_bill(bill(total_amount=3000.0), form(attendees=["A", "B", "C"]), Ledger())
    assert [v.clause for v in r.violations] == ["7.4"] and r.reimbursable == 2400.0


# ---------------------------------------------------------------- judge + merge + node
class FakeJudge:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def with_structured_output(self, schema, **kw):
        def run(messages):
            self.calls.append(messages)
            a = self.answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return schema.model_validate(a)

        return RunnableLambda(run)


def judgement(**over):
    j = {"policy_category": "meals", "is_personal": False, "compliant": True, "violations": [],
         "policy_reference": ["7.2"], "summary": "Meal on approved trip."}
    j.update(over)
    return j


def state(*receipts, **form_kw):
    return {"claim_id": "C1", "receipts": [{"bill": b, "ok": True, "data": d} for b, d in receipts],
            "claim_form": form_kw}


def test_node_rules_only(index):
    out = make_policy_node(index=index, use_llm=False)(state(("2.png", SAREE), ("meal.png", JAIPUR_MEAL),
                                                             base_city="Jaipur"))
    assert all(f["source"] == "policy" for f in out["flags"])
    assert any("[3.1] Personal expense" in m for m in flags_of(out, "high"))
    assert any("[7.6] Meal in base city" in m for m in flags_of(out, "high"))
    r0 = out["policy_results"][0]
    assert {"1.3", "3.1"} <= set(r0["retrieved_clauses"]) and not r0["llm_used"]
    s = out["policy_summary"]
    assert s["compliant"] is False and s["bills_total"] == 6121.5 and s["reimbursable_total"] == 0
    assert s["assumptions"] == ["Grade not given, assumed L2"]


def test_node_with_llm_judge_adds_findings(index):
    llm_says = judgement(compliant=False, violations=[
        {"rule": "Meal included in hotel tariff", "clause": "Clause 7.5", "reason": "Breakfast in hotel bill",
         "severity": "medium"},
        {"rule": "Made-up rule", "clause": "42.1", "reason": "hallucinated", "severity": "high"}])
    judge = FakeJudge([llm_says])
    out = make_policy_node(llm=judge, index=index, use_llm=True)(
        state(("meal.png", JAIPUR_MEAL), trip_start="2026-11-17", trip_end="2026-11-19", approvals="manager"))
    msgs = flags_of(out)
    assert any(m.startswith("[7.5] Meal included in hotel tariff (LLM)") for m in msgs)
    assert any("[42.1]" in f["message"] and f["severity"] == "low" for f in out["flags"])  # invented clause
    r = out["policy_results"][0]
    assert r["llm_used"] and r["compliant"] is False and "7.5" in r["policy_reference"]
    prompt = judge.calls[0][1].content
    assert "POLICY CLAUSES" in prompt and "[7.2]" in prompt and "Pizza Junction" in prompt


def test_llm_personal_overrides_reimbursable(index):
    judge = FakeJudge([judgement(is_personal=True, compliant=False, summary="Gift shopping, not business")])
    out = make_policy_node(llm=judge, index=index, use_llm=True)(
        state(("meal.png", JAIPUR_MEAL), trip_start="2026-11-17", trip_end="2026-11-19", approvals="manager"))
    r = out["policy_results"][0]
    assert r["reimbursable"] == 0 and r["violations"][0]["clause"] == "3.1"


def test_llm_failure_falls_back_to_rules(index):
    judge = FakeJudge([RuntimeError("429"), RuntimeError("429"), RuntimeError("429")])
    out = make_policy_node(llm=judge, index=index, use_llm=True)(state(("2.png", SAREE)))
    assert any("LLM judge failed" in m for m in flags_of(out, "low"))
    assert any("[3.1]" in m for m in flags_of(out, "high"))


def test_merge_category_disagreement_note():
    rr = check_bill(JAIPUR_MEAL, form(trip_start="2026-11-18", approvals=["manager"]), Ledger())
    res = merge(rr, PolicyJudgement(**judgement(policy_category="client_entertainment")), None)
    assert res["violations"][-1]["rule"] == "Category check" and res["violations"][-1]["severity"] == "low"
    assert res["compliant"] is True


def test_claimed_more_than_bills(index):
    out = make_policy_node(index=index, use_llm=False)(
        state(("meal.png", JAIPUR_MEAL), trip_start="2026-11-18", approvals="manager", claimed_amount=4325.5))
    assert any(m.startswith("[3.5] Claimed amount") for m in flags_of(out, "high"))


def test_skips_failed_ocr(index):
    out = make_policy_node(index=index, use_llm=False)({"receipts": [{"bill": "x.png", "ok": False, "data": None}]})
    assert out["policy_results"] == [{"bill": "x.png", "skipped_reason": "OCR failed or not a bill"}]
    assert out["policy_summary"]["bills_total"] == 0


def test_policy_effective_date_constant():
    from expense_audit.policy.rules import POLICY_EFFECTIVE

    assert POLICY_EFFECTIVE == date(2026, 11, 1)


def test_embeddings_failure_falls_back_to_hash(monkeypatch, tmp_path):
    import expense_audit.policy.index as ix

    monkeypatch.setenv("EMBEDDINGS_PROVIDER", "fastembed")
    monkeypatch.setattr(ix, "get_embeddings", lambda s=None: (_ for _ in ()).throw(RuntimeError("no internet")))
    out = make_policy_node(use_llm=False)(state(("2.png", SAREE)))
    assert any("used offline hash embeddings" in m for m in flags_of(out, "low"))
    assert out["policy_results"][0]["retrieved_clauses"]


@pytest.mark.parametrize("data,cat", [
    (bill(vendor_name="Trishna Restaurant", vendor_address="Fort, Mumbai"), "meals"),       # 'Fort' in address
    (bill(vendor_name="Taj Palace Hotel", expense_category="lodging",
          line_items=[{"description": "Room tariff", "amount": 4000}]), "hotel"),            # 'Palace' hotel
    (bill(vendor_name="City Palace Museum", expense_category="other",
          line_items=[{"description": "Adult entry ticket", "amount": 400}]), "not_covered"),
])
def test_place_words_do_not_mislead(data, cat):
    assert classify(data, form())[0] == cat


def test_business_class_flight_and_international_approvals():
    biz = bill(vendor_name="IndiGo", expense_category="travel",
               line_items=[{"description": "Business Class Mumbai-Delhi", "amount": 28000}],
               subtotal=28000.0, tax={}, total_amount=28000.0)
    r = check_bill(biz, form(approvals=["manager"], documents=["boarding_pass"]), Ledger())
    assert r.reimbursable == 0.0
    assert any(v.severity == "high" and v.clause == "6.10" for v in r.violations)

    # International flight missing dept_head and finance_head approvals (6.1)
    intl = bill(vendor_name="Air India", currency="USD", vendor_gstin=None, expense_category="travel",
                line_items=[{"description": "Economy flight SFO-BLR", "amount": 1200}],
                subtotal=1200.0, tax={}, total_amount=1200.0)
    r_intl = check_bill(intl, form(approvals=["manager"], documents=["boarding_pass"]), Ledger())
    assert any(v.clause == "6.1" and v.severity == "medium" and "dept_head" in v.reason for v in r_intl.violations)
