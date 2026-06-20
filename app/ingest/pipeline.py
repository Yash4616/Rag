"""Batch ingest: data/raw -> load -> chunk -> embed -> upsert into pgvector.

Idempotent per embed_model: existing rows for the active embedder are replaced, so
re-running after editing the corpus or chunk settings is safe. Run via `make ingest`
or `python -m app.ingest.pipeline`.
"""
from __future__ import annotations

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
    print(f"[ingest] {len(rows)} chunks; embedding with {embedder.name} (dim={embedder.dim}) ...")

    embeddings = embedder.embed_documents([r[3] for r in rows])
    if embeddings.shape[1] != settings.embed_dim:
        raise ValueError(
            f"Embedding dim {embeddings.shape[1]} != configured EMBED_DIM {settings.embed_dim}"
        )

    print(f"[ingest] writing {len(rows)} rows (embed_model={embedder.name}) ...")
    with sync_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE embed_model = %s", (embedder.name,))
            cur.executemany(
                "INSERT INTO chunks "
                "(doc_id, source_path, chunk_index, text, embedding, token_count, embed_model) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [
                    (r[0], r[1], r[2], r[3], emb, r[4], embedder.name)
                    for r, emb in zip(rows, embeddings, strict=True)
                ],
            )
        conn.commit()

        # Build the BM25 index over the just-written rows (ids are per embed_model).
        indexed = conn.execute(
            "SELECT id, text FROM chunks WHERE embed_model = %s ORDER BY id",
            (embedder.name,),
        ).fetchall()

    from app.retrievers.bm25 import build_bm25_index

    bm25_dir = build_bm25_index(
        texts=[r[1] for r in indexed],
        chunk_ids=[r[0] for r in indexed],
        embed_model=embedder.name,
    )
    print(f"[ingest] BM25 index -> {bm25_dir}")

    stats = {
        "documents": len(docs),
        "chunks": len(rows),
        "embed_model": embedder.name,
        "dim": int(embeddings.shape[1]),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    print(f"[ingest] done: {stats}")
    return stats


if __name__ == "__main__":
    run_ingest()
