"""Thin service layer between the UI (Streamlit) and the LangGraph pipeline.

Keeps all graph / checkpoint / database calls out of the UI code, so they can be tested
without Streamlit and reused later (FastAPI, notifications ...).

    svc = ClaimService()                                  # real models, data/ paths from .env
    for node, update in svc.submit(claim):                # streams one step per agent
        ...
    svc.pending_reviews()                                 # claims paused at human_review
    svc.resume(claim_id, {"decision": "reject", "comment": "...", "reviewer": "M1"})
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any, Iterator, Optional

from langgraph.types import Command

from expense_audit.config import get_settings, project_path
from expense_audit.store.checkpoints import sqlite_checkpointer, thread_config
from expense_audit.store.claims_db import ClaimsStore

# Shown in the UI while the graph runs
NODE_LABELS = {
    "precheck": "0. Precheck: already-processed files (no AI)",
    "already_processed": "All bills seen before: skipped OCR and AI",
    "ocr": "1. OCR agent: reading bills",
    "validation": "2. Validation agent: maths, GST, dates",
    "duplicate": "3a. Duplicate agent: earlier claims",
    "policy": "3b. Policy agent: rules + RAG + LLM judge",
    "summary": "4. Summary agent",
    "router": "5. Router",
    "auto_approve": "Auto-approved",
    "human_review": "Sent to human review",
    "report": "Report saved",
}


def new_claim_id() -> str:
    return f"CLM-{uuid.uuid4().hex[:8].upper()}"


class ClaimService:
    def __init__(self, graph=None, store: ClaimsStore | None = None, checkpoint_db: str | None = None):
        """graph: a compiled graph WITH a checkpointer (tests inject one with fake models)."""
        s = get_settings()
        self.checkpoint_db = project_path(checkpoint_db or s.checkpoint_db)
        self.store = store or ClaimsStore()
        if graph is None:
            from expense_audit.graph import build_graph

            graph = build_graph(store=self.store, checkpointer=sqlite_checkpointer(self.checkpoint_db))
        self.graph = graph

    # ---------------------------------------------------------------- run
    def submit(self, claim: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
        """Run a new claim, yielding (node_name, update) after every node. Ends at report or at
        human_review ('__interrupt__')."""
        claim = dict(claim)
        claim.setdefault("claim_id", new_claim_id())
        cfg = thread_config(claim["claim_id"])
        for chunk in self.graph.stream(claim, cfg, stream_mode="updates"):
            for node, update in chunk.items():
                yield node, (update if isinstance(update, dict) else {"value": update})

    def resume(self, claim_id: str, answer: dict[str, Any]) -> dict[str, Any]:
        """Give the reviewer's answer to a paused claim. Returns the new state values."""
        cfg = thread_config(claim_id)
        self.graph.invoke(Command(resume=answer), cfg)
        return self.state(claim_id)

    def known_files(self, files: list[tuple[str, bytes]], claim_id: Optional[str] = None) -> list[dict[str, Any]]:
        """Which uploads were already processed (exact same file). Used to warn at upload time."""
        from expense_audit.agents.precheck import find_known

        _, skipped = find_known([{"content": b, "filename": n} for n, b in files], self.store, claim_id)
        return skipped

    # ---------------------------------------------------------------- read
    def state(self, claim_id: str) -> dict[str, Any]:
        snap = self.graph.get_state(thread_config(claim_id))
        values = dict(snap.values or {})
        values["_next"] = list(snap.next or [])
        values["_interrupt"] = next((i.value for t in snap.tasks for i in t.interrupts), None)
        return values

    def is_waiting(self, claim_id: str) -> bool:
        return "human_review" in (self.graph.get_state(thread_config(claim_id)).next or ())

    def _thread_ids(self) -> list[str]:
        if not self.checkpoint_db.exists():
            return []
        con = sqlite3.connect(str(self.checkpoint_db))
        try:
            rows = con.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
        except sqlite3.OperationalError:
            rows = []
        finally:
            con.close()
        return [r[0] for r in rows]

    def pending_reviews(self) -> list[dict[str, Any]]:
        """Claims paused at human_review, newest risk first."""
        out = []
        for tid in self._thread_ids():
            st = self.state(tid)
            if "human_review" not in st["_next"]:
                continue
            cs = st.get("claim_summary") or {}
            ps = st.get("policy_summary") or {}
            out.append({"claim_id": tid, "employee_id": st.get("employee_id"),
                        "employee_name": st.get("employee_name"), "bills": len(st.get("receipts") or []),
                        "bills_total": ps.get("bills_total"), "suggested": ps.get("reimbursable_total"),
                        "risk_score": cs.get("risk_score"), "hint": cs.get("reviewer_hint"),
                        "high_flags": sum(1 for f in st.get("flags") or [] if f["severity"] == "high")})
        return sorted(out, key=lambda x: -(x["risk_score"] or 0))

    def decisions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.store._conn() as c:  # noqa: SLF001 - small read helper
            rows = c.execute("SELECT claim_id, employee_id, status, amount, decided_by, reviewer, comment, "
                             "risk_score, decided_at FROM decisions ORDER BY decided_at DESC LIMIT ?",
                             (limit,)).fetchall()
        return [dict(r) for r in rows]

    def report(self, claim_id: str) -> Optional[dict[str, Any]]:
        row = self.store.get_decision(claim_id)
        return json.loads(row["report_json"]) if row and row.get("report_json") else None
