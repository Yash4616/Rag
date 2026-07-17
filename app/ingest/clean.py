"""Strip repeated header/footer/banner boilerplate from a document set.

Such boilerplate (page footers, cover banners, page numbers) recurs across pages/documents and
dilutes embeddings, inflates BM25 lexical overlap, and weakens cross-encoder relevance — i.e. it
hurts *ranking*. We detect lines whose normalized form either recurs across many documents
(shared banners) or repeats many times within a single document (per-page headers/footers), and
drop them. Generic — no corpus-specific strings — so it carries over to other corpora.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from app.ingest.loaders import Document

_WS = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+")


def _normalize(line: str) -> str:
    """Lowercase, collapse whitespace, mask digits — so 'Page 2' and 'Page 7' match."""
    return _DIGITS.sub("#", _WS.sub(" ", line.strip().lower()))


def find_boilerplate(
    docs: list[Document],
    *,
    min_doc_ratio: float = 0.4,
    min_repeats_in_doc: int = 4,
    max_line_len: int = 80,
) -> set[str]:
    n_docs = len(docs)
    doc_threshold = max(2, math.ceil(min_doc_ratio * n_docs))
    doc_freq: Counter[str] = Counter()
    boiler: set[str] = set()

    for doc in docs:
        within: Counter[str] = Counter()
        for raw in doc.text.splitlines():
            norm = _normalize(raw)
            if norm and len(raw) <= max_line_len:
                within[norm] += 1
        for norm in within:
            doc_freq[norm] += 1
        # per-page headers/footers repeated within this document
        boiler.update(norm for norm, c in within.items() if c >= min_repeats_in_doc)

    # banners shared across many documents
    boiler.update(norm for norm, df in doc_freq.items() if df >= doc_threshold)
    return boiler


def strip_boilerplate(
    docs: list[Document], max_line_len: int = 80
) -> tuple[list[Document], int]:
    """Return cleaned docs and the number of lines removed. No-op for < 3 docs."""
    if len(docs) < 3:
        return docs, 0
    boiler = find_boilerplate(docs, max_line_len=max_line_len)
    if not boiler:
        return docs, 0

    removed = 0
    cleaned: list[Document] = []
    for doc in docs:
        kept: list[str] = []
        for raw in doc.text.splitlines():
            if len(raw) <= max_line_len and _normalize(raw) in boiler:
                removed += 1
                continue
            kept.append(raw)
        cleaned.append(
            Document(doc_id=doc.doc_id, source_path=doc.source_path, text="\n".join(kept).strip())
        )
    return cleaned, removed
