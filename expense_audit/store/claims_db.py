"""SQLite store of every bill that went through the pipeline (data/claims.db).

Used by
  - Duplicate agent: find the same / a near-identical bill in earlier claims
  - Policy agent   : amounts already claimed this month / day / financial year (caps)

One row per (claim_id, bill). Re-running the same claim id replaces its rows, so a
claim never matches itself.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator, Optional

from expense_audit.config import get_settings, project_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS bills (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id       TEXT NOT NULL,
    employee_id    TEXT,
    employee_name  TEXT,
    bill           TEXT NOT NULL,
    vendor_name    TEXT,
    vendor_key     TEXT,
    vendor_gstin   TEXT,
    invoice_number TEXT,
    invoice_key    TEXT,
    invoice_date   TEXT,
    total_amount   REAL,
    category       TEXT,
    reimbursable   REAL,
    file_sha256    TEXT,
    image_hash     TEXT,
    created_at     TEXT NOT NULL,
    UNIQUE (claim_id, bill)
);
CREATE INDEX IF NOT EXISTS ix_bills_invoice ON bills (invoice_key);
CREATE INDEX IF NOT EXISTS ix_bills_sha ON bills (file_sha256);
CREATE INDEX IF NOT EXISTS ix_bills_emp_cat ON bills (employee_id, category, invoice_date);
CREATE TABLE IF NOT EXISTS decisions (
    claim_id      TEXT PRIMARY KEY,
    employee_id   TEXT,
    status        TEXT NOT NULL,      -- approved | partially_approved | rejected | escalated
    amount        REAL,
    decided_by    TEXT,               -- auto | human
    reviewer      TEXT,
    comment       TEXT,
    risk_score    INTEGER,
    report_json   TEXT,
    decided_at    TEXT NOT NULL
);
"""

COLUMNS = ("claim_id", "employee_id", "employee_name", "bill", "vendor_name", "vendor_key", "vendor_gstin",
           "invoice_number", "invoice_key", "invoice_date", "total_amount", "category", "reimbursable",
           "file_sha256", "image_hash")


class ClaimsStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(":memory:") if str(path) == ":memory:" else project_path(path or get_settings().claims_db_path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._mem: Optional[sqlite3.Connection] = None
        with self._conn() as c:
            c.executescript(SCHEMA)
            if str(self.path) != ":memory:":
                c.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        if str(self.path) == ":memory:":  # tests: keep one connection alive
            if self._mem is None:
                self._mem = sqlite3.connect(":memory:", check_same_thread=False)
                self._mem.row_factory = sqlite3.Row
            yield self._mem
            self._mem.commit()
            return
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---------------------------------------------------------------- write
    def save_bill(self, row: dict[str, Any]) -> None:
        vals = {k: row.get(k) for k in COLUMNS}
        vals["created_at"] = datetime.now().isoformat(timespec="seconds")
        cols = ", ".join(vals)
        qs = ", ".join("?" for _ in vals)
        with self._conn() as c:
            c.execute(f"INSERT OR REPLACE INTO bills ({cols}) VALUES ({qs})", list(vals.values()))

    def update_claim_reimbursable(self, claim_id: str, per_bill: dict[str, float]) -> None:
        """Persist the final per-bill reimbursable amounts after policy + decision."""
        if not claim_id:
            return
        with self._conn() as c:
            for bill, amt in per_bill.items():
                c.execute("UPDATE bills SET reimbursable = ? WHERE claim_id = ? AND bill = ?",
                          (round(float(amt), 2), claim_id, bill))

    def save_decision(self, claim_id: str, employee_id: Optional[str], decision: dict[str, Any],
                      risk: Optional[int], report_json: str) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO decisions (claim_id, employee_id, status, amount, decided_by, reviewer, "
                      "comment, risk_score, report_json, decided_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (claim_id, employee_id, decision.get("status"), decision.get("amount"), decision.get("by"),
                       decision.get("reviewer"), decision.get("comment"), risk, report_json,
                       decision.get("decided_at") or datetime.now().isoformat(timespec="seconds")))

    def get_decision(self, claim_id: str) -> Optional[dict[str, Any]]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM decisions WHERE claim_id = ?", (claim_id,)).fetchone()
        return dict(r) if r else None

    # ---------------------------------------------------------------- read
    def other_claims(self, claim_id: Optional[str]) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM bills WHERE claim_id IS NOT ? ORDER BY id", (claim_id,)).fetchall()
        return [dict(r) for r in rows]

    def find_file(self, sha: str, exclude_claim: Optional[str] = None) -> Optional[dict[str, Any]]:
        """Earliest successfully read bill with this exact file hash in another claim, with that claim's
        decision (if any)."""
        with self._conn() as c:
            r = c.execute(
                "SELECT b.*, d.status AS decision_status, d.amount AS decision_amount FROM bills b "
                "LEFT JOIN decisions d ON d.claim_id = b.claim_id "
                "WHERE b.file_sha256 = ? AND b.claim_id IS NOT ? AND b.total_amount IS NOT NULL "
                "ORDER BY b.id LIMIT 1", (sha, exclude_claim)).fetchone()
        return dict(r) if r else None

    def category_total(self, employee_id: Optional[str], category: str, start: date, end: date,
                       exclude_claim: Optional[str] = None) -> float:
        """Amount already claimed by this employee in [start, end] for a policy category (earlier claims)."""
        if not employee_id:
            return 0.0
        with self._conn() as c:
            r = c.execute(
                "SELECT COALESCE(SUM(COALESCE(reimbursable, total_amount)), 0) FROM bills "
                "WHERE employee_id = ? AND category = ? AND invoice_date BETWEEN ? AND ? AND claim_id IS NOT ?",
                (employee_id, category, start.isoformat(), end.isoformat(), exclude_claim)).fetchone()
        return float(r[0] or 0)

    def count(self) -> int:
        with self._conn() as c:
            return int(c.execute("SELECT COUNT(*) FROM bills").fetchone()[0])

    def clear(self) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM bills")
