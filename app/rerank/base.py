from __future__ import annotations

from typing import Protocol

from app.retrievers.base import Candidate


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[Candidate], top_n: int) -> list[Candidate]:
        ...
