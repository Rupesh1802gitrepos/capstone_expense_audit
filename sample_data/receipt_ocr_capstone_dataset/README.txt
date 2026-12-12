OCR RECEIPT VERIFICATION CAPSTONE - SYNTHETIC TEST SET
========================================================
All receipts are fictional test artifacts. They are marked SAMPLE DOCUMENT / NOT VALID FOR PAYMENT.
No real employee, customer, transaction, GSTIN, or invoice data is used.

Files:
01 Airtel monthly statement - clean telecom statement
02 Jio broadband bill - arithmetic mismatch
03 Swiggy food invoice - clean food receipt
04 Zomato receipt - faded image and missing GSTIN
05 Uber trip receipt - tilted travel receipt
06 Ola ride invoice - deliberately inconsistent total
07 Hotel invoice - duplicate invoice number scenario (duplicates sample 01)
08 Indian Oil fuel receipt - blurred thermal-paper style

Use answer_key.csv as ground truth for evaluation. The test labels are scenario labels, not policy verdicts.
Your agent should extract fields first, calculate totals independently, assign confidence, and route uncertain or anomalous cases for human review.
No reimbursement eligibility limits were supplied, so this set tests extraction and anomaly detection rather than final policy approval.
