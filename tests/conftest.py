"""Keep every test offline and away from your real data/claims.db and faiss_index/."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def offline_env(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_PROVIDER", "hash")          # no model download
    monkeypatch.setenv("FAISS_INDEX_DIR", str(tmp_path / "faiss_index"))
    monkeypatch.setenv("CLAIMS_DB_PATH", str(tmp_path / "claims.db"))
    monkeypatch.setenv("POLICY_USE_LLM", "false")               # tests inject a fake judge when needed
    monkeypatch.setenv("CLAIM_DEFAULT_GRADE", "L2")
    monkeypatch.setenv("CLAIM_DEFAULT_BASE_CITY", "Bengaluru")
    monkeypatch.setenv("SUMMARY_USE_LLM", "false")
    monkeypatch.setenv("CHECKPOINT_DB", str(tmp_path / "checkpoints.db"))
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
