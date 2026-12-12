"""LangGraph checkpointer saved to SQLite (data/checkpoints.db), so a claim paused for human
review can be resumed later, from another process or the Streamlit app. thread_id = claim_id."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from expense_audit.config import get_settings, project_path


def sqlite_checkpointer(path: str | Path | None = None):
    from langgraph.checkpoint.sqlite import SqliteSaver

    p = project_path(path or get_settings().checkpoint_db)
    p.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(p), check_same_thread=False))


def thread_config(claim_id: str) -> dict:
    return {"configurable": {"thread_id": claim_id}}
