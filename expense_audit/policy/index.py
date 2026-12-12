"""Policy RAG index: policy PDF -> clause chunks -> embeddings -> FAISS saved to a local folder.

    from expense_audit.policy.index import load_policy_index
    idx = load_policy_index()                    # builds faiss_index/ on first use, then loads it
    idx.search("alcohol in restaurant bill", sections=["3", "7"], k=4)
    idx.get_clause("7.6")

Chunking: one chunk per numbered clause (e.g. "6.5" with its limits table), plus one
chunk for each section's summary box, the Definitions / Documents / Approval tables and
Annexure A. Each chunk keeps metadata {clause, section, section_title, page} so the judge
can cite "clause 7.6" and retrieval can be filtered by section.

The index is rebuilt automatically when the PDF, the embeddings model or the chunker changes
(checked through faiss_index/meta.json).

Embeddings (EMBEDDINGS_PROVIDER in .env):
  fastembed (default) - BAAI/bge-small-en-v1.5, runs locally on CPU, no API key
                        (downloads ~130 MB model once from Hugging Face)
  hash                - tiny offline bag-of-words hashing, no download (tests / no internet)
  openai | gemini     - API embeddings (need OPENAI_API_KEY / GOOGLE_API_KEY)
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import warnings
import zlib
from pathlib import Path
from typing import Optional, Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from expense_audit.config import Settings, get_settings, project_path

log = logging.getLogger(__name__)
CHUNKER_VERSION = 1

# ------------------------------------------------------------------ PDF -> clause chunks
_FOOTER = re.compile(r"(Page \d+ of \d+|Sample policy prepared for demonstration|^Employee Expense Reimbursement Policy$"
                     r"|^Zenith Technologies Pvt Ltd \| Employee Expense)")
_SECTION = re.compile(r"^(\d{1,2})\.\s+([A-Z].{2,80})$")
_CLAUSE_ALONE = re.compile(r"^(\d{1,2}\.\d{1,2})$")
_CLAUSE_INLINE = re.compile(r"^(\d{1,2}\.\d{1,2})\s+([A-Z].*)$")
_ANNEX = re.compile(r"^Annexure\s+([A-Z])\s*:?\s*(.*)$")


def _pdf_lines(pdf: Path) -> list[tuple[int, str]]:
    import pymupdf

    out: list[tuple[int, str]] = []
    with pymupdf.open(pdf) as doc:
        for pno, page in enumerate(doc, start=1):
            for line in page.get_text().splitlines():
                line = line.strip()
                if line and not _FOOTER.search(line):
                    out.append((pno, line))
    return out


def chunk_policy(pdf: str | Path) -> list[Document]:
    """Split the policy into clause-level Documents."""
    lines = _pdf_lines(Path(pdf))
    chunks: list[dict] = []
    section, title = "0", "Policy header"
    cur = {"clause": "header", "section": section, "section_title": title, "page": 1, "lines": []}

    def flush():
        if cur["lines"]:
            chunks.append(dict(cur))

    for pno, line in lines:
        m_sec, m_annex = _SECTION.match(line), _ANNEX.match(line)
        m_clause = _CLAUSE_ALONE.match(line) or _CLAUSE_INLINE.match(line)
        if m_sec and not m_clause and int(m_sec.group(1)) <= 20:
            flush()
            section, title = m_sec.group(1), m_sec.group(2).strip()
            cur = {"clause": f"{section}.0", "section": section, "section_title": title, "page": pno, "lines": []}
        elif m_annex:
            flush()
            section, title = m_annex.group(1), f"Annexure {m_annex.group(1)}: {m_annex.group(2)}".strip(": ")
            cur = {"clause": f"Annexure {section}", "section": section, "section_title": title, "page": pno,
                   "lines": []}
        elif m_clause and m_clause.group(1).split(".")[0] == section:
            flush()
            cur = {"clause": m_clause.group(1), "section": section, "section_title": title, "page": pno,
                   "lines": [m_clause.group(2)] if m_clause.lastindex == 2 else []}
        else:
            cur["lines"].append(line)
    flush()

    docs = []
    for c in chunks:
        body = re.sub(r"\s+", " ", " ".join(c["lines"])).strip()
        label = "Summary" if c["clause"].endswith(".0") else c["clause"]
        head = f"[{label}] Section {c['section']}. {c['section_title']}"
        docs.append(Document(page_content=f"{head}\n{body}",
                             metadata={k: c[k] for k in ("clause", "section", "section_title", "page")}))
    return docs


# ------------------------------------------------------------------ embeddings
class HashEmbeddings(Embeddings):
    """Offline bag-of-words (+ bigrams) feature hashing. No download, deterministic. Good enough
    for a 7-page policy where the query words appear in the clause; use fastembed for real runs."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    @staticmethod
    def _tokens(text: str) -> list[str]:
        words = [w[:-1] if len(w) > 4 and w.endswith("s") else w for w in re.findall(r"[a-z0-9]+", text.lower())]
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for t in self._tokens(text):
            h = zlib.crc32(t.encode())
            v[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        v = [math.copysign(math.log1p(abs(x)), x) for x in v]
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def get_embeddings(s: Settings | None = None) -> tuple[Embeddings, str]:
    """Return (embeddings, name). The name is stored in meta.json to detect model changes."""
    s = s or get_settings()
    p, model = s.embeddings_provider, s.embeddings_model
    if p == "hash":
        return HashEmbeddings(), "hash-1024"
    if p == "fastembed":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from langchain_community.embeddings import FastEmbedEmbeddings
        model = model or "BAAI/bge-small-en-v1.5"
        return FastEmbedEmbeddings(model_name=model), f"fastembed:{model}"
    if p == "openai":
        from langchain_openai import OpenAIEmbeddings

        model = model or "text-embedding-3-small"
        return OpenAIEmbeddings(model=model), f"openai:{model}"
    if p == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        model = model or "gemini-embedding-001"
        return GoogleGenerativeAIEmbeddings(model=model), f"gemini:{model}"
    raise ValueError(f"EMBEDDINGS_PROVIDER must be fastembed | hash | openai | gemini, got {p!r}")


# ------------------------------------------------------------------ FAISS index
def _faiss_cls():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # langchain-community prints a sunset notice
        from langchain_community.vectorstores import FAISS
    return FAISS


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


class PolicyIndex:
    def __init__(self, store, docs: list[Document]):
        self.store = store
        self.docs = docs
        self._by_clause = {d.metadata["clause"]: d for d in docs}

    def search(self, query: str, sections: Optional[Sequence[str]] = None, k: int = 6) -> list[Document]:
        flt = None
        if sections:
            allowed = set(sections)
            flt = lambda md: md.get("section") in allowed  # noqa: E731
        return self.store.similarity_search(query, k=k, filter=flt, fetch_k=max(50, k * 5))

    def get_clause(self, clause: str) -> Optional[Document]:
        if clause in ("Effective date", "header"):
            return self._by_clause.get("header")
        if re.fullmatch(r"\d{1,2}", clause or ""):  # whole section, e.g. "9" -> its first chunk
            clause = f"{clause}.0"
        return self._by_clause.get(clause)


def build_policy_index(pdf: str | Path | None = None, index_dir: str | Path | None = None,
                       embeddings: Embeddings | None = None, emb_name: str | None = None,
                       s: Settings | None = None) -> PolicyIndex:
    s = s or get_settings()
    pdf = project_path(pdf or s.policy_pdf)
    index_dir = project_path(index_dir or s.faiss_index_dir)
    if embeddings is None:
        embeddings, emb_name = get_embeddings(s)
    if not pdf.exists():
        raise FileNotFoundError(f"Policy PDF not found: {pdf} (set POLICY_PDF in .env)")
    docs = chunk_policy(pdf)
    store = _faiss_cls().from_documents(docs, embeddings)
    index_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(index_dir))
    meta = {"pdf": pdf.name, "pdf_md5": _md5(pdf), "embeddings": emb_name or type(embeddings).__name__,
            "chunker_version": CHUNKER_VERSION, "chunks": len(docs)}
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    log.info("Built policy FAISS index: %s chunks -> %s", len(docs), index_dir)
    return PolicyIndex(store, docs)


def load_policy_index(pdf: str | Path | None = None, index_dir: str | Path | None = None,
                      embeddings: Embeddings | None = None, emb_name: str | None = None,
                      s: Settings | None = None) -> PolicyIndex:
    """Load faiss_index/ if it matches the current PDF + embeddings, else (re)build it."""
    s = s or get_settings()
    pdf_p = project_path(pdf or s.policy_pdf)
    dir_p = project_path(index_dir or s.faiss_index_dir)
    if embeddings is None:
        embeddings, emb_name = get_embeddings(s)
    emb_name = emb_name or type(embeddings).__name__
    meta_f = dir_p / "meta.json"
    if meta_f.exists() and pdf_p.exists():
        meta = json.loads(meta_f.read_text())
        if (meta.get("pdf_md5") == _md5(pdf_p) and meta.get("embeddings") == emb_name
                and meta.get("chunker_version") == CHUNKER_VERSION):
            # our own file written by build_policy_index, so pickle loading is safe here
            store = _faiss_cls().load_local(str(dir_p), embeddings, allow_dangerous_deserialization=True)
            docs = list(store.docstore._dict.values())
            return PolicyIndex(store, docs)
        log.info("Policy index out of date (PDF or embeddings changed); rebuilding")
    return build_policy_index(pdf_p, dir_p, embeddings, emb_name, s)


def load_policy_index_safe(s: Settings | None = None) -> tuple[PolicyIndex, Optional[str]]:
    """Like load_policy_index, but if the configured embeddings cannot load (no internet for the
    fastembed model download, missing API key) fall back to offline hash embeddings.
    Returns (index, warning or None)."""
    s = s or get_settings()
    try:
        return load_policy_index(s=s), None
    except FileNotFoundError:
        raise
    except Exception as e:  # noqa: BLE001
        if s.embeddings_provider == "hash":
            raise
        log.warning("Embeddings %s failed (%s); falling back to offline hash embeddings", s.embeddings_provider, e)
        idx = load_policy_index(embeddings=HashEmbeddings(), emb_name="hash-1024", s=s)
        return idx, f"{s.embeddings_provider} embeddings failed ({str(e)[:120]}); used offline hash embeddings"
