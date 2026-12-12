# Expense Claim Audit (LangGraph capstone)

Pipeline: Streamlit upload -> **1. OCR agent** -> 2. Validation -> 3. Duplicate || Policy RAG -> Summary -> Router -> Auto-approve / Human review -> Report.

Ab tak **OCR agent** aur **Validation agent** bane hain (graph: `START -> ocr -> validation -> END`).

## Folder structure

```
expense_audit/
  config.py              # .env settings (provider, model, retries, thresholds)
  llm.py                 # Gemini / OpenAI / Anthropic vision LLM factory
  state.py               # ClaimState shared by all LangGraph nodes
  graph.py               # pipeline graph (abhi: START -> ocr -> validation -> END)
  schemas/receipt.py     # Pydantic ReceiptExtraction model
  agents/ocr_agent.py    # extract_receipt() + ocr_node (LangGraph node)
  agents/validation_agent.py  # pure-Python checks: maths, GST, date, required fields
  tools/gstin_lookup.py  # mock GSTIN verification API (small fake registry)
  utils/documents.py     # image/PDF -> base64 images
  utils/gst.py           # GSTIN regex + checksum, state codes
scripts/
  run_ocr.py             # CLI: run OCR + Validation on bills, prints flags
  make_sample_receipt.py # creates sample_data/sample_receipt.jpg/.pdf
tests/test_ocr_agent.py         # offline tests (fake LLM, no API key)
tests/test_validation_agent.py  # offline tests for validation rules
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
python -m scripts.run_ocr sample_data\sample_receipt.jpg
python -m scripts.run_ocr sample_data\sample_receipt.pdf --provider openai
python -m scripts.run_ocr sample_data\sample_receipt.jpg --provider anthropic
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
