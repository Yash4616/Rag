"""RAG orchestration = retrieval service (toggleable stages) + generator."""
from __future__ import annotations

import asyncio

from psycopg import AsyncConnection

from app.config import settings
from app.generate.ollama_llm import OllamaGenerator
from app.generate.prompt import build_messages
from app.retrievers.base import Candidate
from app.retrievers.service import RetrievalService


class RAGPipeline:
    def __init__(
        self, service: RetrievalService, generator: OllamaGenerator | None = None
    ) -> None:
        self.service = service
        self.generator = generator

    async def retrieve(
        self, conn: AsyncConnection, question: str, top_k: int
    ) -> list[Candidate]:
        return await self.service.retrieve(conn, question, top_k=top_k)

    async def answer(
        self, conn: AsyncConnection, question: str, top_k: int | None = None
    ) -> tuple[str, list[Candidate]]:
        if self.generator is None:
            raise RuntimeError("RAGPipeline has no generator configured")
        k = top_k or settings.rerank_top_n
        candidates = await self.service.retrieve(conn, question, top_k=k)
        messages = build_messages(question, candidates)
        answer = await asyncio.to_thread(self.generator.generate, messages)
        return answer, candidates
