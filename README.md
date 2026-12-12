# Expense Claim Audit (LangGraph capstone)

Pipeline: Streamlit upload -> **1. OCR agent** -> 2. Validation -> 3. Duplicate || Policy RAG -> Summary -> Router -> Auto-approve / Human review -> Report.

Pura pipeline + Streamlit UI ban gaya hai:

```
START -> precheck -+-> ocr -> validation -> +-> duplicate -+-> summary -> router -+-> auto_approve -+-> report -> END
                   |                        +-> policy ----+                     +-> human_review -+
                   +-> already_processed (every bill seen before: 0 LLM calls) ---------^ (interrupt)
```
- **precheck** (`agents/precheck.py`, no LLM): har bill ka SHA-256 file hash `data/claims.db` mein dekha jata hai.
  Bilkul same file pehle process ho chuki hai to OCR / policy judge / summary LLM call **nahi** hoti; HIGH flag (3.4)
  aata hai ki kis claim mein aur kya decision tha. File mein kuch bhi badla (ek digit bhi) to hash alag, poora pipeline
  chalega aur Duplicate agent tampering pakdega. Sab bills purane hon to claim seedha human review mein (0 LLM calls).
  `SKIP_KNOWN_BILLS=false` se band.
- Duplicate aur Policy parallel chalte hain; dono `flags` mein add karte hain (additive reducer). Summary dono ka wait karta hai.
- **Router** agent nahi hai, plain Python hai (`agents/router.py`): `router` node `route` likhta hai, phir
  `add_conditional_edges` auto_approve ya human_review chunta hai.
- **human_review** LangGraph `interrupt()` se ruk jata hai; state `data/checkpoints.db` (SQLite checkpointer) mein save
  hoti hai, isliye reviewer baad mein bhi resume kar sakta hai.

## Folder structure

```
app/
  streamlit_app.py       # Streamlit entry: sidebar + 3 pages (streamlit run app/streamlit_app.py)
  views.py               # pages: Submit claim, Reviewer inbox, History
  components.py          # flag tables, bill viewer, result tabs
.streamlit/config.toml   # port 8501, upload limit, theme
expense_audit/
  config.py              # .env settings (provider, model, retries, thresholds)
  llm.py                 # Gemini / OpenAI / Anthropic vision LLM factory
  state.py               # ClaimState shared by all LangGraph nodes
  graph.py               # pipeline graph: ocr -> validation -> (duplicate || policy) -> summary -> router -> ...
  service.py             # ClaimService: submit (streams per node), pending_reviews, resume, decisions (used by UI)
  claim_form.py          # ClaimForm: grade, base city, trip dates, purpose, attendees, approvals (+ defaults)
  schemas/receipt.py     # Pydantic ReceiptExtraction model
  agents/ocr_agent.py    # extract_receipt() + ocr_node (LangGraph node)
  agents/validation_agent.py  # pure-Python checks: maths, GST, date, required fields
  agents/duplicate_agent.py   # same file / invoice no / altered copy / near-identical image (SQLite)
  agents/policy_agent.py      # rules + FAISS clause retrieval + LLM judge (Pydantic PolicyJudgement)
  agents/summary_agent.py     # reviewer summary (LLM writes words, Python gives risk score + recommendation)
  agents/router.py            # auto-approve check (10.3, Section 11) + router node + conditional edge
  agents/review.py            # auto_approve, human_review (interrupt), report (JSON + DB + notify)
  policy/rules.py        # Annexure A limits, categories, prohibited items, caps (pure Python)
  policy/index.py        # policy PDF -> clause chunks -> embeddings -> FAISS (faiss_index/)
  policy/cities.py       # city -> Tier 1/2/3
  store/claims_db.py     # SQLite store of all checked bills + final decisions (data/claims.db)
  store/checkpoints.py   # LangGraph SqliteSaver (data/checkpoints.db), thread_id = claim_id
  utils/image_hash.py    # sha256 + 256-bit dHash of a bill image
  tools/gstin_lookup.py  # mock GSTIN verification API (small fake registry)
  utils/documents.py     # image/PDF -> base64 images
  utils/gst.py           # GSTIN regex + checksum, state codes
scripts/
  run_claim.py           # CLI: full pipeline on one claim (bills + claim form flags), prints flags
  run_ocr.py             # old name, same as run_claim.py
  build_policy_index.py  # (re)build faiss_index/ and try a search
  make_sample_receipt.py # creates sample_data/sample_receipt.jpg/.pdf
tests/test_ocr_agent.py         # offline tests (fake LLM, no API key)
tests/test_validation_agent.py  # offline tests for validation rules
tests/test_duplicate_agent.py   # offline tests (in-memory SQLite, receipts drawn with PIL)
tests/test_policy_agent.py      # offline tests (hash embeddings, fake LLM judge)
tests/test_graph.py             # whole pipeline, duplicate || policy in parallel
tests/test_summary_router.py    # summary, router, interrupt + resume, report, CLI
tests/test_precheck.py          # same file again -> zero OCR/LLM calls; changed file -> full pipeline
tests/test_streamlit_app.py     # ClaimService + Streamlit pages render / reviewer click (AppTest, no browser)
```

## Setup (Windows PowerShell)

```powershell
cd E:\capstone_expense_audit
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then set LLM_PROVIDER and its key (GOOGLE_/OPENAI_/ANTHROPIC_API_KEY) in .env
```

## Run

```powershell
pytest -q                                              # offline tests, no key needed
python -m scripts.build_policy_index --query "alcohol with dinner"   # builds faiss_index/ (first time downloads ~130 MB model)
python -m scripts.run_claim sample_data\receipts\2.png               # saree bill -> personal -> asks you approve/reject
python -m scripts.run_claim sample_data\receipts\R2.png --employee-id E2   # same challan, other date -> duplicate
python -m scripts.run_claim sample_data\bill_013.png --base-city Bengaluru --trip-start 2026-11-17 --trip-end 2026-11-19 --purpose "Client visit Jaipur" --approvals manager
python -m scripts.run_claim sample_data\sample_receipt.jpg --no-policy-llm --no-save
python -m scripts.run_claim sample_data\receipts\1.png --no-prompt                  # leaves it waiting for review
python -m scripts.run_claim --resume CLI-xxxxxxxx --decision reject --comment "Sightseeing, personal (3.1)"
```

`.env` is in `.gitignore`. Never put API keys in code or README.

## How the OCR agent works

1. Bill (JPG/PNG/WEBP/PDF, path or Streamlit bytes) -> images (PDF pages rendered at 200 dpi, max 5 pages; photos auto-rotated and resized).
2. Vision LLM gets a system prompt + images and must answer in the `ReceiptExtraction` schema (`with_structured_output`).
3. Pydantic validates and normalises (GSTIN uppercase, `Rs.` -> `INR`, day-first dates -> ISO, `"1,300.00"` -> 1300.0; total must be present or marked unclear).
4. **Retry:** if validation fails, the model is shown its own answer + the exact error and asked again (up to `OCR_MAX_RETRIES`). API errors (e.g. 429) retry with backoff.
5. Node output into the state: `receipts` (one per bill), `ocr_confidence` (lowest across bills), and `flags`:
   - high: bill unreadable after retries / not a bill / total missing
   - medium: confidence below `OCR_MIN_CONFIDENCE`
   - low: some fields unclear

The OCR agent only **reads** the bill. Math, GSTIN registry, date and policy checks are for the next agents.

## Using it in the graph

```python
from expense_audit.agents.ocr_agent import ocr_node
graph.add_node("ocr", ocr_node)
# Streamlit: state["bills"] = [{"content": f.getvalue(), "filename": f.name} for f in uploaded_files]
```

## How the Validation agent works (no LLM)

Reads `state["receipts"]`, writes `state["validations"]` (one per bill, with computed numbers) and adds
`flags` with `source="validation"`. Bills where OCR failed or that are not bills are skipped.

| Check | Rule | Severity |
|---|---|---|
| Total | (subtotal, else line items - discount) + all taxes (+ round off) = printed total, within `VALIDATION_AMOUNT_TOLERANCE` (Rs 1). Tax-inclusive items are accepted. | high |
| Line items | qty x rate = amount; items - discount (+ round off) = subtotal | medium |
| Combined GST | if only `other_tax` was read and seller has a GSTIN: split half CGST / half SGST (IGST if buyer is in another state) | - |
| GSTIN | bad format / unknown state code | high |
| GSTIN | checksum fails | medium |
| GSTIN | mock registry says Cancelled / Suspended | high |
| GSTIN | not found in mock registry | low |
| GSTIN missing | GST charged, or total above `VALIDATION_GSTIN_REQUIRED_ABOVE` | medium |
| Tax type | IGST together with CGST/SGST | high |
| Tax type | CGST != SGST; IGST within same state; CGST/SGST across states (needs buyer GSTIN) | medium |
| Date | in the future | high |
| Date | older than `VALIDATION_MAX_BILL_AGE_DAYS` (90) from `claim_form["claim_date"]` or today | medium |
| Required | vendor name, invoice number, invoice date | medium |

Mock registry GSTINs for demos (`tools/gstin_lookup.py`): `27AAPFU0939F1ZV` Active, `24AAACC1206D1ZM` Active,
`07AAFCN8722Q1ZS` Cancelled, `09AABCM3321L1ZI` Suspended.

## Claim form (what the employee fills next to the bills)

The policy needs facts that are not on the bill. CLI flags today, Streamlit form later
(`state["claim_form"]`, see `expense_audit/claim_form.py`):

| Field | Used for | Default |
|---|---|---|
| `employee_grade` L1-L4 | hotel nightly limit (6.7) | `CLAIM_DEFAULT_GRADE` = L2 |
| `base_city` | meals / cab in base city (7.6, 6.6), hotel in base city | `CLAIM_DEFAULT_BASE_CITY` = Bengaluru |
| `expense_city` | city tier; blank = read from vendor address, else base city | - |
| `trip_start`, `trip_end` | on approved travel? nights for hotel | - |
| `purpose` | cab business purpose, client event detection | - |
| `attendees`, `client_attendees` | working meal Rs 800/head (7.4), client Rs 3,000/head (8.3) | - |
| `approvals` | manager / dept_head / finance_head / cfo prior approvals (1.3, 6.1, 8.2) | none |
| `documents` | prescription (5.5), boarding_pass (6.9) | none |
| `claimed_amount`, `claim_date` | 3.5 claimed > bill total; validation bill age | - |

Defaults used are listed in `policy_summary["assumptions"]` so the reviewer sees them.

## How the Duplicate agent works (no LLM)

Every checked bill is saved in SQLite `data/claims.db` (`CLAIMS_DB_PATH`, gitignored). Each new bill is
compared with all earlier claims and with the bills before it in the same claim. Flags `source="duplicate"`, clause 3.4.

| Check | Severity |
|---|---|
| Exact same file (sha256) | high |
| Same vendor + invoice number + date + amount | high |
| Same invoice number but date or amount changed (e.g. saree challan 23-10 vs 23-08, ticket 400 vs 4400) | high |
| Same vendor + date + amount, no invoice number match | medium |
| Picture almost identical (256-bit dHash, <= `DUPLICATE_IMAGE_MAX_DISTANCE` bits) | medium, high if date/amount differ |

Same claim id re-run replaces its own rows (never matches itself). Each CLI run gets a new claim id.
Different employee claiming the same bill is called out in the message. Delete `data/claims.db` to start fresh.

## How the Policy agent works (rules + RAG + LLM judge)

1. **Rules (Python, `policy/rules.py`)**: maps the bill to a policy category (internet_mobile, medical,
   flight, cab, hotel, rail_bus, meals, client_entertainment, not_covered), finds the city tier, and checks the
   Annexure A numbers: telecom Rs 1,500/month, medical Rs 25,000/FY, cab 1,500 / 2,500 airport / 4,000 abroad,
   hotel by grade x tier, meals per day by tier, Rs 800 working meal, Rs 3,000/head client + approvals,
   alcohol/tobacco, personal items (clothing, sightseeing), fuel (not a policy category).
   Monthly / daily / yearly caps add earlier claims of the same `employee_id` from `data/claims.db`.
   Over-limit = capped, not rejected (3.5); output has `reimbursable` per bill.
2. **Retrieve (FAISS)**: the policy PDF is split into one chunk per clause (71 chunks, metadata clause/section/page),
   embedded with fastembed `BAAI/bge-small-en-v1.5` (local CPU, no key) and saved with `save_local` to `faiss_index/`.
   Search is filtered to the category's sections, plus the exact clauses the rules cited. Rebuilt automatically
   when the PDF or embeddings change. No internet for the model download -> falls back to offline `hash` embeddings (low flag).
3. **LLM judge**: same provider as OCR (Claude Sonnet in your .env, or `POLICY_MODEL`), Pydantic
   `PolicyJudgement` = `policy_category, is_personal, compliant, violations[rule, clause, reason, severity],
   policy_reference, summary`. It adds what rules cannot see (personal use, purpose mismatch); rule numbers are not
   redone. A violation citing a clause that does not exist in the policy is downgraded to low (hallucination guard).
4. Output: `policy_results` (per bill), `policy_summary` (claim total, reimbursable total, assumptions) and
   `flags` with `source="policy"`, message starts with the clause, e.g. `[7.6] Alcohol and tobacco never reimbursed`.
   `POLICY_USE_LLM=false` or `--no-policy-llm` = rules + RAG only (no API cost).

## Summary agent

Runs after Duplicate and Policy. Output `claim_summary` (Pydantic `ClaimSummary`):

| Field | Who fills it |
|---|---|
| `summary_text` (3-5 sentences, clause numbers) | LLM |
| `key_reasons` [reason, clause, source, severity] (max 5, only from flags) | LLM |
| `reviewer_hint`: approve / approve_partial / reject | LLM (only a hint: the system never rejects, 10.4) |
| `recommendation`: approve / human_review | Python, same check as the Router |
| `risk_score` 0-100, `risk_level` | Python: high 35, medium 12, low 2 points, +15 for low OCR confidence |

`SUMMARY_USE_LLM=false` or LLM error -> a template summary with the same fields (and a low flag on error).

## Router, human review and report

Auto-approve (10.3 + Section 11) only if: a bill was read, OCR confidence OK, **no HIGH/MEDIUM flag**
(LOW flags are notes; `ROUTER_BLOCK_ON_LOW=true` to block on them), no duplicate, policy compliant and
reimbursable amount <= `AUTO_APPROVE_LIMIT` (Rs 25,000). Otherwise `human_review`. `route_reasons` says why.

`human_review` calls `interrupt(payload)` (payload = summary, flags, why review, suggested amount). Resume with
`Command(resume={"decision": "approve|approve_partial|reject", "amount": ..., "comment": ..., "reviewer": ...})`
and `{"configurable": {"thread_id": claim_id}}`. Invalid answer -> asked again. Reject / partial without a
reason gets a note (10.4). Reviewer = claimant -> `escalated` (11.2).

`report` writes `reports/<claim_id>.json`, saves the decision in `data/claims.db` (table `decisions`) and logs a
notification text (email stub) with the payment (11.1) / appeal (10.5) line.

## Run the UI (Streamlit)

```powershell
pip install -r requirements.txt
streamlit run app/streamlit_app.py          # opens http://localhost:8501
```

- **Submit claim**: claim form (employee, grade, base city, trip dates, purpose, attendees, approvals,
  documents) + upload one or more bills. "Run audit" shows each agent finishing live, then tabs:
  Summary, Bills (image + OCR fields + line items), Validation, Duplicate, Policy (clauses), All flags, Raw JSON.
- **Reviewer inbox**: every claim paused at `human_review` (read from `data/checkpoints.db`), sorted by risk.
  Bill image, summary, flags; decide approve / approve_partial / reject with a reason -> graph resumes -> report.
- **History**: decided claims (`data/claims.db`), notification text, download the JSON report.

Demo script: submit `sample_data\receipts\2.png` (saree, goes to review), then `R2.png` (duplicate of 2.png),
then a clean meal bill with "business travel" ticked and manager approval (auto-approved). Decide the saree in
Reviewer inbox and show it in History.

### Docker / EC2

```bash
docker build -t expense-audit .
docker run -d -p 8501:8501 --env-file .env -v $(pwd)/data:/app/data -v $(pwd)/reports:/app/reports expense-audit
```
All paths (`CLAIMS_DB_PATH`, `CHECKPOINT_DB`, `REPORTS_DIR`, `FAISS_INDEX_DIR`, `POLICY_PDF`) come from `.env`.
On EC2 open port 8501 in the security group (or put Nginx in front). The API key stays in `.env`, never in the image.
