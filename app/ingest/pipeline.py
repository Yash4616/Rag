"""Batch ingest: data/raw -> load -> chunk -> embed -> upsert into pgvector.

Idempotent per embed_model: existing rows for the active embedder are replaced, so
re-running after editing the corpus or chunk settings is safe. Run via `make ingest`
or `python -m app.ingest.pipeline`.
"""
from __future__ import annotations

try:  # preload torch before pydantic native exts (Windows access-violation fix)
    import torch  # noqa: F401
except ModuleNotFoundError:
    pass

import time
from typing import Any

from app.config import settings
from app.db import sync_connection
from app.embedders import get_embedder
from app.ingest.chunker import (
    Chunker,
    TokenCounter,
    make_approx_token_counter,
    make_bge_m3_token_counter,
)
from app.ingest.loaders import load_documents


def _build_token_counter() -> TokenCounter:
    """bge-m3 tokenizer when using the HF embedder; otherwise (or if HF is unreachable)
    a dependency-free approximate counter so ingest never blocks on a HuggingFace download."""
    if settings.embed_provider == "bge_m3":
        try:
            return make_bge_m3_token_counter(settings.embed_model)
        except Exception as exc:  # noqa: BLE001 - any HF/network failure -> approximate
            print(f"[ingest] WARN: bge-m3 tokenizer unavailable ({exc}); using approx counter")
            return make_approx_token_counter()
    print("[ingest] using approximate token counter (non-HF embed provider)")
    return make_approx_token_counter()


def run_ingest() -> dict[str, Any]:
    t0 = time.perf_counter()
    embedder = get_embedder()

    print(f"[ingest] loading documents from {settings.data_raw_dir} ...")
    docs = load_documents(settings.data_raw_dir)
    if not docs:
        raise SystemExit(
            f"No documents found in {settings.data_raw_dir}. Drop PDFs/markdown there."
        )
    print(f"[ingest] {len(docs)} documents")

    if settings.strip_boilerplate:
        from app.ingest.clean import strip_boilerplate

        docs, removed = strip_boilerplate(docs)
        print(f"[ingest] stripped {removed} repeated boilerplate lines")

    chunker = Chunker(
        max_tokens=settings.chunk_tokens,
        overlap=settings.chunk_overlap,
        token_counter=_build_token_counter(),
    )

    rows: list[tuple[str, str, int, str, int]] = []
    for doc in docs:
        for ch in chunker.split(doc.text):
            rows.append((doc.doc_id, doc.source_path, ch.chunk_index, ch.text, ch.token_count))
    if not rows:
        raise SystemExit("No chunks produced — check the source files.")
    print(
        f"[ingest] {len(rows)} chunks; embedding with {embedder.name} (dim={embedder.dim}) ...",
        flush=True,
    )

    # Embed + insert in batches with a commit per batch: bounds memory and makes progress durable
    # (a mid-run crash keeps the committed batches instead of losing every embedding).
    insert_sql = (
        "INSERT INTO chunks "
        "(doc_id, source_path, chunk_index, text, embedding, token_count, embed_model) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s)"
    )
    batch_size = 128
    dim: int | None = None
    inserted = 0
    with sync_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE embed_model = %s", (embedder.name,))
        conn.commit()
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            embs = embedder.embed_documents([r[3] for r in batch])
            if dim is None:
                dim = int(embs.shape[1])
                if dim != settings.embed_dim:
                    raise ValueError(
                        f"Embedding dim {dim} != configured EMBED_DIM {settings.embed_dim}"
                    )
            with conn.cursor() as cur:
                cur.executemany(
                    insert_sql,
                    [
                        (r[0], r[1], r[2], r[3], emb, r[4], embedder.name)
                        for r, emb in zip(batch, embs, strict=True)
                    ],
                )
            conn.commit()
            inserted += len(batch)
            print(f"[ingest] embedded+inserted {inserted}/{len(rows)}", flush=True)

        # Build the BM25 index over the just-written rows (ids are per embed_model).
        indexed = conn.execute(
            "SELECT id, text FROM chunks WHERE embed_model = %s ORDER BY id",
            (embedder.name,),
        ).fetchall()
    assert dim is not None  # rows is non-empty (guarded above), so the loop ran

    from app.retrievers.bm25 import build_bm25_index

    bm25_dir = build_bm25_index(
        texts=[r[1] for r in indexed],
        chunk_ids=[r[0] for r in indexed],
        embed_model=embedder.name,
    )
    print(f"[ingest] BM25 index -> {bm25_dir}", flush=True)

    stats = {
        "documents": len(docs),
        "chunks": len(rows),
        "embed_model": embedder.name,
        "dim": dim,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    print(f"[ingest] done: {stats}", flush=True)
    return stats


if __name__ == "__main__":
    run_ingest()
