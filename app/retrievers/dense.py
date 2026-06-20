"""Dense retrieval over pgvector (cosine). Query embedding runs in a thread so it
doesn't block the event loop."""
from __future__ import annotations

import asyncio

from psycopg import AsyncConnection

from app.config import settings
from app.embedders.base import Embedder
from app.retrievers.base import Candidate

_SQL = (
    "SELECT id, text, doc_id, source_path, chunk_index, "
    "1 - (embedding <=> %s) AS score "
    "FROM chunks WHERE embed_model = %s "
    "ORDER BY embedding <=> %s LIMIT %s"
)


class DenseRetriever:
    def __init__(self, embedder: Embedder, embed_model: str | None = None) -> None:
        self.embedder = embedder
        self.embed_model = embed_model or embedder.name

    async def retrieve(
        self, conn: AsyncConnection, query: str, top_k: int
    ) -> list[Candidate]:
        qv = await asyncio.to_thread(self.embedder.embed_query, query)
        # ef_search can't be parameterized; cast to int to keep it safe.
        await conn.execute(f"SET hnsw.ef_search = {int(settings.hnsw_ef_search)}")
        cur = await conn.execute(_SQL, (qv, self.embed_model, qv, top_k))
        rows = await cur.fetchall()
        return [
            Candidate(
                chunk_id=row[0],
                text=row[1],
                doc_id=row[2],
                source_path=row[3],
                chunk_index=row[4],
                score=float(row[5]),
                rank=i + 1,
            )
            for i, row in enumerate(rows)
        ]
