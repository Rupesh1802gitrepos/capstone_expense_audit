# Expense Claim Audit (LangGraph Capstone)

Multi-agent expense claim audit pipeline with a Streamlit UI:

**Pipeline:** Streamlit upload / CLI → **0. Precheck** → **1. OCR** → **2. Validation** → **3a. Duplicate ∥ 3b. Policy (RAG + LLM judge)** → **4. Summary** → **5. Router** → **Auto-approve / Human review** → **Report**.

```
START -> precheck -+-> ocr -> validation -> +-> duplicate -+-> summary -> router -+-> auto_approve -+-> report -> END
                   |                        +-> policy ----+                     +-> human_review -+
                   +-> already_processed (every bill seen before: 0 LLM calls) ---------^ (interrupt)
```

- **Precheck** (`agents/precheck.py`, no LLM): checks each bill's SHA-256 file hash against `data/claims.db`. If an identical file was already processed, OCR / Policy LLM / Summary LLM calls are skipped and a `HIGH` flag (clause 3.4) notes the prior claim and decision. If even one byte changed, the full pipeline runs and the Duplicate agent catches tampering. If all bills were seen before, the claim goes straight to human review (0 LLM calls). Disable with `SKIP_KNOWN_BILLS=false`.
- **Parallel branches:** Duplicate and Policy run in parallel and append to `flags` using an additive reducer; Summary waits for both.
- **Router** (`agents/router.py`, pure Python): sets `route` and routes via `add_conditional_edges` to `auto_approve` or `human_review`.
- **Human review** pauses via LangGraph `interrupt()` and persists state in `data/checkpoints.db` (`SqliteSaver`), so reviewers can resume later from the UI or CLI.

## Folder structure

```
app/
  streamlit_app.py       # Streamlit entry: sidebar + 3 pages (streamlit run app/streamlit_app.py)
  views.py               # Pages: Submit claim, Reviewer inbox, History
  components.py          # Flag tables, bill viewer, result tabs
.streamlit/config.toml   # Port 8501, 20 MB upload limit, theme
expense_audit/
  config.py              # .env settings (provider, model, retries, thresholds)
  llm.py                 # Gemini / OpenAI / Anthropic vision & text LLM factory
  state.py               # ClaimState shared by all LangGraph nodes
  graph.py               # Pipeline graph: precheck -> ocr -> validation -> (duplicate || policy) -> summary -> router -> ...
  service.py             # ClaimService: submit (streams per node), pending_reviews, resume, decisions
  claim_form.py          # ClaimForm: grade, base city, trip dates, purpose, attendees, approvals (+ defaults)
  schemas/receipt.py     # Pydantic ReceiptExtraction model
  agents/precheck.py     # Exact-file precheck against SQLite
  agents/ocr_agent.py    # extract_receipt() + ocr_node (LangGraph node)
  agents/validation_agent.py  # Pure-Python checks: maths, GST, date, required fields
  agents/duplicate_agent.py   # Same file / invoice no / altered copy / near-identical image (SQLite)
  agents/policy_agent.py      # Rules + FAISS clause retrieval + LLM judge (Pydantic PolicyJudgement)
  agents/summary_agent.py     # Reviewer summary (LLM text + Python risk score & recommendation)
  agents/router.py            # Auto-approve check (10.3, Section 11) + router node + conditional edge
  agents/review.py            # auto_approve, human_review (interrupt), report (JSON + DB + notify)
  policy/rules.py        # Annexure A limits, categories, prohibited items, caps (pure Python)
  policy/index.py        # Policy PDF -> clause chunks -> embeddings -> FAISS (faiss_index/)
  policy/cities.py       # City -> Tier 1/2/3
  store/claims_db.py     # SQLite store of all checked bills + final decisions (data/claims.db)
  store/checkpoints.py   # LangGraph SqliteSaver (data/checkpoints.db), thread_id = claim_id
  tools/gstin_lookup.py  # Mock GSTIN verification API (demo registry)
  utils/image_hash.py    # SHA-256 + 256-bit dHash of a bill image
  utils/documents.py     # Image/PDF -> base64 images
  utils/gst.py           # GSTIN regex + checksum, state codes
k8s/
  configmap.yaml         # Non-secret environment configuration for Minikube / K8s
  secret.yaml.example    # Template for LLM API keys
  pvc.yaml               # 1Gi ReadWriteOnce PersistentVolumeClaim (data, reports, faiss_index)
  deployment.yaml        # Single-replica Deployment (strategy: Recreate) + health probes
  service.yaml           # NodePort Service (8501 -> 30501)
scripts/
  run_claim.py           # CLI: full pipeline on one claim (bills + claim form flags), prints flags
  run_ocr.py             # Legacy alias for run_claim.py
  build_policy_index.py  # (Re)build faiss_index/ and run a test query
  make_sample_receipt.py # Creates sample_data/sample_receipt.jpg/.pdf
tests/
  conftest.py                    # Shared test fixtures
  test_ocr_agent.py              # Offline tests (fake LLM, no API key)
  test_validation_agent.py       # Offline tests for validation rules
  test_duplicate_agent.py        # Offline tests (in-memory SQLite, PIL receipts)
  test_policy_agent.py           # Offline tests (hash embeddings, fake LLM judge)
  test_graph.py                  # Full pipeline, duplicate || policy in parallel
  test_summary_router.py         # Summary, router, interrupt + resume, report, CLI
  test_precheck.py               # Same file -> zero OCR/LLM calls; changed file -> full pipeline
  test_streamlit_app.py          # ClaimService + Streamlit pages render / reviewer click (AppTest)
Dockerfile               # Container image for Streamlit + pipeline on port 8501
.dockerignore            # Excludes .env, venv, data/, reports/, faiss_index/
.env.example             # Sample environment configuration
```

## Setup

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then set LLM_PROVIDER and its key (GOOGLE_/OPENAI_/ANTHROPIC_API_KEY)
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env    # then set LLM_PROVIDER and its key (GOOGLE_/OPENAI_/ANTHROPIC_API_KEY)
```

`.env` is listed in `.gitignore` and `.dockerignore`. Never commit API keys.

## Run (Tests & CLI)

```bash
pytest -q                                              # offline tests, no API key needed
python -m scripts.build_policy_index --query "alcohol with dinner"   # builds faiss_index/ (first run downloads ~130 MB model)
python -m scripts.run_claim sample_data/receipts/2.png               # saree bill -> personal -> asks approve/reject
python -m scripts.run_claim sample_data/receipts/R2.png --employee-id E2   # same challan, other date -> duplicate
python -m scripts.run_claim sample_data/bill_013.png --base-city Bengaluru --trip-start 2026-11-17 --trip-end 2026-11-19 --purpose "Client visit Jaipur" --approvals manager
python -m scripts.run_claim sample_data/sample_receipt.jpg --no-policy-llm --no-save
python -m scripts.run_claim sample_data/receipts/1.png --no-prompt                  # leaves it waiting for review
python -m scripts.run_claim --resume CLI-xxxxxxxx --decision reject --comment "Sightseeing, personal (3.1)"
```

## How the OCR agent works

1. Bill (`JPG`/`PNG`/`WEBP`/`PDF`, file path or Streamlit bytes) → images (PDF pages rendered at 200 dpi, max `OCR_MAX_PDF_PAGES=5` pages; photos auto-rotated and resized).
2. Vision LLM receives a system prompt + images and responds in the `ReceiptExtraction` schema (`with_structured_output`).
3. Pydantic validates and normalizes fields (GSTIN uppercase, `Rs.` → `INR`, day-first dates → ISO, `"1,300.00"` → `1300.0`; total must be present or marked unclear).
4. **Retry:** if validation fails, the model is shown its own output + the exact error and asked again (up to `OCR_MAX_RETRIES`). Transient API errors (e.g., 429) retry with backoff.
5. Node output into `ClaimState`: `receipts` (one per bill), `ocr_confidence` (lowest across bills), and `flags`:
   - `high`: bill unreadable after retries / not a bill / total missing
   - `medium`: confidence below `OCR_MIN_CONFIDENCE`
   - `low`: some fields unclear

The OCR agent only **reads** the bill. Math, GSTIN registry, date, and policy checks happen in downstream agents.

```python
from expense_audit.agents.ocr_agent import ocr_node
graph.add_node("ocr", ocr_node)
# Streamlit: state["bills"] = [{"content": f.getvalue(), "filename": f.name} for f in uploaded_files]
```

## How the Validation agent works (no LLM)

Reads `state["receipts"]`, writes `state["validations"]` (one per bill, with computed numbers), and adds `flags` with `source="validation"`. Unreadable or non-bill uploads are skipped.

| Check | Rule | Severity |
|---|---|---|
| Total | `(subtotal, else line items - discount) + all taxes (+ round off) = printed total`, within `VALIDATION_AMOUNT_TOLERANCE` (Rs 1). Tax-inclusive items are accepted. | high |
| Line items | `qty × rate = amount`; `items - discount (+ round off) = subtotal` | medium |
| Combined GST | If only `other_tax` was read and seller has a GSTIN: split half CGST / half SGST (IGST if buyer is in another state) | - |
| GSTIN | Bad format / unknown state code | high |
| GSTIN | Checksum fails | medium |
| GSTIN | Mock registry says Cancelled / Suspended | high |
| GSTIN | Not found in mock registry | low |
| GSTIN missing | GST charged, or total above `VALIDATION_GSTIN_REQUIRED_ABOVE` | medium |
| Tax type | IGST together with CGST/SGST | high |
| Tax type | CGST != SGST; IGST within same state; CGST/SGST across states (needs buyer GSTIN) | medium |
| Date | In the future | high |
| Date | Older than `VALIDATION_MAX_BILL_AGE_DAYS` (90) from `claim_form["claim_date"]` or today | medium |
| Required | Vendor name, invoice number, invoice date | medium |

Mock registry GSTINs for demos (`tools/gstin_lookup.py`): `27AAPFU0939F1ZV` (Active), `24AAACC1206D1ZM` (Active), `07AAFCN8722Q1ZS` (Cancelled), `09AABCM3321L1ZI` (Suspended).

## Claim form

Policy checks require context not printed on a bill (supported via both the Streamlit form in `app/views.py` and CLI flags in `scripts/run_claim.py`, stored in `state["claim_form"]` / `expense_audit/claim_form.py`):

| Field | Used for | Default |
|---|---|---|
| `employee_grade` (`L1`–`L4`) | Hotel nightly limit (6.7) | `CLAIM_DEFAULT_GRADE` (`L2`) |
| `base_city` | Meals / cab in base city (7.6, 6.6), hotel in base city | `CLAIM_DEFAULT_BASE_CITY` (`Bengaluru`) |
| `expense_city` | City tier; blank = read from vendor address, else base city | - |
| `trip_start`, `trip_end` | On approved travel? Nights for hotel | - |
| `purpose` | Cab business purpose, client event detection | - |
| `attendees`, `client_attendees` | Working meal Rs 800/head (7.4), client Rs 3,000/head (8.3) | - |
| `approvals` | `manager` / `dept_head` / `finance_head` / `cfo` prior approvals (1.3, 6.1, 8.2) | none |
| `documents` | `prescription` (5.5), `boarding_pass` (6.9), `insurer_letter` | none |
| `claimed_amount`, `claim_date` | 3.5 claimed > bill total; validation bill age | - |

Any defaults applied are recorded in `policy_summary["assumptions"]` for the reviewer.

## How the Duplicate agent works (no LLM)

Every checked bill is saved in SQLite `data/claims.db` (`CLAIMS_DB_PATH`, gitignored). Each new bill is compared against earlier claims and prior bills within the same claim, emitting `flags` with `source="duplicate"` (clause 3.4).

| Check | Severity |
|---|---|
| Exact same file (`sha256`) | high |
| Same vendor + invoice number + date + amount | high |
| Same invoice number but date or amount changed (e.g., saree challan `23-10` vs `23-08`, ticket `400` vs `4400`) | high |
| Same vendor + date + amount, no invoice number match | medium |
| Near-identical image (256-bit dHash, <= `DUPLICATE_IMAGE_MAX_DISTANCE` bits) | medium (`high` if date/amount differ) |

Re-running the same `claim_id` replaces its own rows (never matches itself). Different employees claiming the same bill are called out in the flag message. Delete `data/claims.db` to reset history.

## How the Policy agent works (rules + RAG + LLM judge)

1. **Rules (`policy/rules.py`, Python):** maps each bill to a policy category (`internet_mobile`, `medical`, `flight`, `cab`, `hotel`, `rail_bus`, `meals`, `client_entertainment`, `not_covered`), resolves city tier, and enforces Annexure A caps: telecom Rs 1,500/month, medical Rs 25,000/FY, cab 1,500 / 2,500 airport / 4,000 abroad, hotel by grade × tier, meals per day by tier, Rs 800 working meal, Rs 3,000/head client + approvals, alcohol/tobacco, personal items (clothing, sightseeing), fuel (not covered). Monthly/daily/yearly caps sum prior claims for the same `employee_id` from `data/claims.db`. Over-limit items are capped rather than rejected (3.5), reporting `reimbursable` per bill.
2. **Retrieve (FAISS):** splits the policy PDF into one chunk per clause (71 chunks with `clause`/`section`/`page` metadata), embeds locally with `fastembed` (`BAAI/bge-small-en-v1.5`, CPU, no key), and saves to `faiss_index/`. Retrieval filters to the category's sections plus rule-cited clauses, and rebuilds automatically if the PDF or embeddings config changes. If offline and the model isn't cached, falls back to `hash` embeddings (with a `low` flag).
3. **LLM judge:** uses the configured `LLM_PROVIDER` (or `POLICY_MODEL` override in `.env`) to return `PolicyJudgement` (`policy_category, is_personal, compliant, violations[rule, clause, reason, severity], policy_reference, summary`), catching semantic issues rules can't see (personal use, purpose mismatch). Any violation citing a non-existent policy clause is downgraded to `low` (hallucination guard).
4. **Output:** `policy_results` (per bill), `policy_summary` (claim total, reimbursable total, assumptions), and `flags` with `source="policy"`, prefixed with the clause (e.g., `[7.6] Alcohol and tobacco never reimbursed`). Set `POLICY_USE_LLM=false` or pass `--no-policy-llm` for rules + RAG only.

## Summary agent

Runs after Duplicate and Policy and outputs `claim_summary` (`ClaimSummary`):

| Field | Who fills it |
|---|---|
| `summary_text` (3–5 sentences, with clause numbers) | LLM |
| `key_reasons` (`[reason, clause, source, severity]`, max 5, strictly from flags) | LLM |
| `reviewer_hint`: `approve` / `approve_partial` / `reject` | LLM (hint only — system never auto-rejects, 10.4) |
| `recommendation`: `approve` / `human_review` | Python (same condition as Router) |
| `risk_score` (`0–100`), `risk_level` | Python: `high` = 35, `medium` = 12, `low` = 2 pts, +15 for low OCR confidence |

`SUMMARY_USE_LLM=false` or an LLM error falls back to a template summary with the same schema (and a `low` flag on error).

## Router, human review, and report

- **Auto-approve (10.3 + Section 11)** triggers only if: at least one bill was read, OCR confidence is OK, **no HIGH/MEDIUM flags** (`LOW` flags are informational unless `ROUTER_BLOCK_ON_LOW=true`), no duplicate, policy compliant, and reimbursable total <= `AUTO_APPROVE_LIMIT` (Rs 25,000). Otherwise routes to `human_review`, with `route_reasons` explaining why.
- **`human_review`** calls `interrupt(payload)` (summary, flags, review reasons, suggested amount). Resume with `Command(resume={"decision": "approve|approve_partial|reject", "amount": ..., "comment": ..., "reviewer": ...})` and `{"configurable": {"thread_id": claim_id}}`. Invalid input re-prompts; reject/partial without a reason adds a note (10.4); if `reviewer == employee_id`, status becomes `escalated` (11.2).
- **`report`** writes `reports/<claim_id>.json`, records the decision in `data/claims.db` (`decisions` table), and logs a notification stub with payment (11.1) / appeal (10.5) text.

## Run the UI (Streamlit)

```bash
streamlit run app/streamlit_app.py          # opens http://localhost:8501
```

- **Submit claim:** claim form (employee, grade, base city, trip dates, purpose, attendees, approvals, documents) + upload bills. "Run audit" streams each node live, then shows tabs: Summary, Bills (image + OCR fields + line items), Validation, Duplicate, Policy (clauses), All flags, Raw JSON.
- **Reviewer inbox:** lists claims paused at `human_review` (from `data/checkpoints.db`), sorted by risk. Inspect bill image, summary, and flags; decide approve / approve_partial / reject with a reason → graph resumes → report saved.
- **History:** decided claims (`data/claims.db`), notification text, and downloadable JSON reports.

**Demo script:** submit `sample_data/receipts/2.png` (saree, routes to review), then `sample_data/receipts/R2.png` (duplicate of `2.png`), then a clean meal bill with business travel ticked and manager approval (auto-approved). Decide the saree claim in **Reviewer inbox** and inspect it in **History**.

## Docker & Kubernetes (Minikube)

### Docker

```bash
docker build -t expense-audit .

# Linux / macOS:
docker run -d --name expense-audit -p 8501:8501 --env-file .env \
  -v $(pwd)/data:/app/data -v $(pwd)/reports:/app/reports expense-audit

# Windows PowerShell:
docker run -d --name expense-audit -p 8501:8501 --env-file .env `
  -v ${PWD}/data:/app/data -v ${PWD}/reports:/app/reports expense-audit
```

All paths (`CLAIMS_DB_PATH`, `CHECKPOINT_DB`, `REPORTS_DIR`, `FAISS_INDEX_DIR`, `POLICY_PDF`) come from `.env`. On EC2, open port `8501` in the security group (or place Nginx in front).

### Minikube (`k8s/`)

The manifests in `k8s/` run a **1-pod** `Deployment` (`replicas: 1`, `strategy.type: Recreate`) backed by a `1Gi` `ReadWriteOnce` PVC (`data`, `reports`, `faiss_index` mounted via `subPath`). Keeping `replicas: 1` is required because `data/claims.db` and `data/checkpoints.db` use local SQLite.

```bash
minikube start
minikube image load expense-audit:latest
kubectl create secret generic expense-audit-secrets --from-env-file=.env
kubectl apply -f k8s/
kubectl rollout status deployment/expense-audit
minikube service expense-audit
```
