from __future__ import annotations

import asyncio
import re

from fastapi import APIRouter, Request

from app.api.schemas import QueryRequest, QueryResponse, RetrievedChunk
from app.db import connection
from app.generate.prompt import REFUSAL_TEXT

router = APIRouter()

_CITATION_RE = re.compile(r"\[#(\d+)\]")


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest, request: Request) -> QueryResponse:
    pipeline = request.app.state.pipeline
    async with connection() as conn:
        answer, candidates = await pipeline.answer(conn, req.question, req.top_k)

    citations = sorted({int(m) for m in _CITATION_RE.findall(answer)})
    refused = REFUSAL_TEXT.lower() in answer.lower()
    return QueryResponse(
        question=req.question,
        answer=answer,
        refused=refused,
        citations=citations,
        chunks=[
            RetrievedChunk(
                chunk_id=c.chunk_id,
                score=round(c.score, 4),
                doc_id=c.doc_id,
                source_path=c.source_path,
                chunk_index=c.chunk_index,
                text=c.text,
            )
            for c in candidates
        ],
    )


@router.post("/ingest")
async def ingest() -> dict[str, object]:
    from app.ingest.pipeline import run_ingest

    return await asyncio.to_thread(run_ingest)
