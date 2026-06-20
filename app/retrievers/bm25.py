"""Lexical retrieval via bm25s. One persisted index per embed_model (chunk ids differ
across the A/B models even though the text is identical), rebuilt on ingest."""
from __future__ import annotations

import json
from pathlib import Path

from app.config import settings


def _stemmer():  # type: ignore[no-untyped-def]
    try:
        import Stemmer

        return Stemmer.Stemmer("english")
    except Exception:
        return None


def _tokenize(texts: list[str], stemmer):  # type: ignore[no-untyped-def]
    import bm25s

    return bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=False)


def index_path(embed_model: str) -> Path:
    return Path(settings.bm25_index_dir) / embed_model.replace("/", "_")


def build_bm25_index(texts: list[str], chunk_ids: list[int], embed_model: str) -> Path:
    import bm25s

    retriever = bm25s.BM25()
    retriever.index(_tokenize(texts, _stemmer()))
    out = index_path(embed_model)
    out.mkdir(parents=True, exist_ok=True)
    retriever.save(str(out))
    (out / "chunk_ids.json").write_text(json.dumps(chunk_ids))
    return out


class BM25Retriever:
    def __init__(self, embed_model: str) -> None:
        import bm25s

        path = index_path(embed_model)
        if not (path / "chunk_ids.json").exists():
            raise FileNotFoundError(f"No BM25 index at {path}. Re-run `make ingest`.")
        self._bm25 = bm25s.BM25.load(str(path), mmap=True)
        self._chunk_ids: list[int] = json.loads((path / "chunk_ids.json").read_text())
        self._stemmer = _stemmer()

    def retrieve(self, query: str, k: int) -> list[tuple[int, float]]:
        k = min(k, len(self._chunk_ids))
        if k == 0:
            return []
        results, scores = self._bm25.retrieve(_tokenize([query], self._stemmer), k=k)
        return [
            (int(self._chunk_ids[int(idx)]), float(score))
            for idx, score in zip(results[0], scores[0], strict=True)
        ]
