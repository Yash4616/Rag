"""Cross-encoder reranker (BAAI/bge-reranker-v2-m3) via sentence-transformers.

Runs locally (GPU, CPU fallback). Ollama has no rerank endpoint, so this stage never
goes through Ollama. Mutates candidate score/rank to the reranker's relevance score.
"""
from __future__ import annotations

from app.config import settings
from app.retrievers.base import Candidate


class CrossEncoderReranker:
    def __init__(
        self, model_name: str | None = None, device: str | None = None, max_length: int = 512
    ) -> None:
        from sentence_transformers import CrossEncoder

        resolved = device or settings.embed_device
        if resolved == "auto":
            try:
                import torch

                resolved = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                resolved = "cpu"
        self.device = resolved
        self._model = CrossEncoder(
            model_name or settings.reranker_model, device=resolved, max_length=max_length
        )

    def rerank(self, query: str, candidates: list[Candidate], top_n: int) -> list[Candidate]:
        if not candidates:
            return []
        scores = self._model.predict(
            [(query, c.text) for c in candidates], show_progress_bar=False
        )
        ordered = sorted(
            zip(candidates, scores, strict=True), key=lambda cs: float(cs[1]), reverse=True
        )
        out: list[Candidate] = []
        for rank, (cand, score) in enumerate(ordered[:top_n], start=1):
            cand.score = float(score)
            cand.rank = rank
            out.append(cand)
        return out
