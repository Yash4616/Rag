"""Local LLM reranker via Ollama — a fully-local drop-in for the cross-encoder when the
HuggingFace reranker weights can't be downloaded.

Pointwise relevance: the LLM scores each (query, passage) 0-10; candidates are re-sorted by
that score. Same interface as CrossEncoderReranker. Slower than a cross-encoder (one LLM
call per candidate), so it scores only the top `rerank_pool` fused candidates.
"""
from __future__ import annotations

import re

from app.config import settings
from app.retrievers.base import Candidate

_SCORE_RE = re.compile(r"-?\d+(?:\.\d+)?")

_SYSTEM = (
    "You are a search relevance grader. Given a QUERY and a PASSAGE, output ONLY a single "
    "number from 0 to 10 rating how well the passage answers the query "
    "(10 = directly and fully answers, 0 = irrelevant). Output the number only, nothing else."
)


def parse_score(text: str | None) -> float:
    """Extract a 0-10 relevance score from the model's reply; clamp and default to 0."""
    match = _SCORE_RE.search(text or "")
    if not match:
        return 0.0
    try:
        value = float(match.group())
    except ValueError:
        return 0.0
    return max(0.0, min(10.0, value))


class OllamaReranker:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        pool_size: int | None = None,
        max_chars: int = 1200,
    ) -> None:
        import ollama

        self._client = ollama.Client(host=host or settings.ollama_host)
        self.model = model or settings.ollama_llm_model
        self.pool_size = pool_size or settings.rerank_pool
        self.max_chars = max_chars

    def _score(self, query: str, text: str) -> float:
        from app.ollama_client import with_retry

        snippet = " ".join(text.split())[: self.max_chars]
        resp = with_retry(
            lambda: self._client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {
                        "role": "user",
                        "content": f"QUERY: {query}\n\nPASSAGE: {snippet}\n\nScore (0-10):",
                    },
                ],
                options={"temperature": 0.0, "num_predict": 6},
            )
        )
        return parse_score(resp["message"]["content"])

    def rerank(self, query: str, candidates: list[Candidate], top_n: int) -> list[Candidate]:
        if not candidates:
            return []
        pool = candidates[: self.pool_size]
        scored = sorted(
            ((c, self._score(query, c.text)) for c in pool),
            key=lambda cs: cs[1],
            reverse=True,
        )
        out: list[Candidate] = []
        for rank, (cand, score) in enumerate(scored[:top_n], start=1):
            cand.score = score
            cand.rank = rank
            out.append(cand)
        return out
