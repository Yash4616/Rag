"""Retrieval orchestration shared by the API and the eval harness.

Stages are independently toggleable so each can be measured:
  dense-only            use_hybrid=False use_rerank=False
  hybrid (RRF)          use_hybrid=True  use_rerank=False
  hybrid + rerank       use_hybrid=True  use_rerank=True
(dense + rerank is also valid: use_hybrid=False use_rerank=True.)
"""
from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import TYPE_CHECKING

from psycopg import AsyncConnection

from app.config import settings
from app.embedders.base import Embedder
from app.rerank.base import Reranker
from app.retrievers.base import Candidate
from app.retrievers.dense import DenseRetriever
from app.retrievers.hybrid_rrf import rrf_fuse

if TYPE_CHECKING:
    from app.retrievers.bm25 import BM25Retriever


async def fetch_chunks_by_ids(
    conn: AsyncConnection, ids: Iterable[int], embed_model: str
) -> dict[int, Candidate]:
    ids = list(ids)
    if not ids:
        return {}
    cur = await conn.execute(
        "SELECT id, text, doc_id, source_path, chunk_index FROM chunks "
        "WHERE embed_model = %s AND id = ANY(%s)",
        (embed_model, ids),
    )
    rows = await cur.fetchall()
    return {
        row[0]: Candidate(
            chunk_id=row[0],
            score=0.0,
            text=row[1],
            doc_id=row[2],
            source_path=row[3],
            chunk_index=row[4],
        )
        for row in rows
    }


def config_flags(config: str) -> tuple[bool, bool]:
    return {
        "dense": (False, False),
        "hybrid": (True, False),
        "hybrid_rerank": (True, True),
        "rerank": (False, True),
    }[config]


class RetrievalService:
    def __init__(
        self,
        embedder: Embedder,
        *,
        bm25: BM25Retriever | None = None,
        reranker: Reranker | None = None,
        use_hybrid: bool = False,
        use_rerank: bool = False,
        embed_model: str | None = None,
    ) -> None:
        self.embedder = embedder
        self.embed_model = embed_model or embedder.name
        self.dense = DenseRetriever(embedder, self.embed_model)
        self.bm25 = bm25
        self.reranker = reranker
        self.use_hybrid = use_hybrid
        self.use_rerank = use_rerank

    async def retrieve(
        self, conn: AsyncConnection, query: str, top_k: int
    ) -> list[Candidate]:
        if not self.use_hybrid and not self.use_rerank:
            return await self.dense.retrieve(conn, query, top_k=top_k)

        # Candidate pool: dense top_k_dense (+ BM25 top_k_bm25 when hybrid).
        dense_cands = await self.dense.retrieve(conn, query, top_k=settings.top_k_dense)
        pool: dict[int, Candidate] = {c.chunk_id: c for c in dense_cands}
        rank_lists: list[list[int]] = [[c.chunk_id for c in dense_cands]]

        if self.use_hybrid and self.bm25 is not None:
            bm25_hits = await asyncio.to_thread(self.bm25.retrieve, query, settings.top_k_bm25)
            rank_lists.append([cid for cid, _ in bm25_hits])
            missing = [cid for cid, _ in bm25_hits if cid not in pool]
            pool.update(await fetch_chunks_by_ids(conn, missing, self.embed_model))

        if self.use_hybrid and len(rank_lists) > 1:
            ordered = [cid for cid, _ in rrf_fuse(rank_lists, k=settings.rrf_k) if cid in pool]
        else:
            ordered = [c.chunk_id for c in dense_cands]

        candidates = [pool[cid] for cid in ordered]

        if self.use_rerank and self.reranker is not None:
            candidates = await asyncio.to_thread(
                self.reranker.rerank, query, candidates[: settings.top_k_dense], top_k
            )
        else:
            candidates = candidates[:top_k]
        for i, cand in enumerate(candidates, start=1):
            cand.rank = i
        return candidates


def build_retrieval_service(
    use_hybrid: bool, use_rerank: bool, embedder: Embedder | None = None
) -> RetrievalService:
    if embedder is None:
        from app.embedders import get_embedder

        embedder = get_embedder()
    bm25 = None
    reranker: Reranker | None = None
    if use_hybrid:
        from app.retrievers.bm25 import BM25Retriever

        bm25 = BM25Retriever(embedder.name)
    if use_rerank:
        if settings.rerank_backend == "ollama":
            from app.rerank.ollama_reranker import OllamaReranker

            reranker = OllamaReranker()
        else:
            from app.rerank.cross_encoder import CrossEncoderReranker

            reranker = CrossEncoderReranker()
    return RetrievalService(
        embedder, bm25=bm25, reranker=reranker, use_hybrid=use_hybrid, use_rerank=use_rerank
    )
