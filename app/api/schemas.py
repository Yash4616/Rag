from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)


class RetrievedChunk(BaseModel):
    chunk_id: int
    score: float
    doc_id: str
    source_path: str
    chunk_index: int
    text: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    citations: list[int]
    chunks: list[RetrievedChunk]
