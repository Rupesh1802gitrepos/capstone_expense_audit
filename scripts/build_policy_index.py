"""Build (or rebuild) the policy FAISS index and try a search.

    python -m scripts.build_policy_index
    python -m scripts.build_policy_index --query "alcohol with dinner" --section 7
    python -m scripts.build_policy_index --embeddings hash      # offline, no model download

The index is saved to faiss_index/ (FAISS_INDEX_DIR). The Policy agent also builds it
automatically on first use, so this script is only needed to rebuild or to inspect.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", choices=["fastembed", "hash", "openai", "gemini"], help="override EMBEDDINGS_PROVIDER")
    ap.add_argument("--query", help="test search")
    ap.add_argument("--section", action="append", help="limit search to section(s), e.g. --section 7")
    ap.add_argument("-k", type=int, default=4)
    args = ap.parse_args()
    if args.embeddings:
        os.environ["EMBEDDINGS_PROVIDER"] = args.embeddings
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("faiss").setLevel(logging.WARNING)

    from expense_audit.config import get_settings, project_path
    from expense_audit.policy.index import build_policy_index

    s = get_settings()
    idx = build_policy_index(s=s)
    print(f"Built {len(idx.docs)} clause chunks from {s.policy_pdf} -> {project_path(s.faiss_index_dir)} "
          f"({s.embeddings_provider})")
    if args.query:
        for d in idx.search(args.query, sections=args.section, k=args.k):
            print(f"\n--- clause {d.metadata['clause']} (page {d.metadata['page']})\n{d.page_content[:400]}")


if __name__ == "__main__":
    main()
