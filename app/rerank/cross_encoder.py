"""Cross-encoder reranker (BAAI/bge-reranker-v2-m3) on raw transformers.

Runs locally (GPU, CPU fallback). Implemented directly on
`AutoModelForSequenceClassification` rather than sentence-transformers' `CrossEncoder`,
which segfaults (access violation) on this Windows/torch stack while raw transformers works.
The model emits one relevance logit per (query, passage) pair; candidates are re-sorted by it.
Point `RERANKER_MODEL` at a HuggingFace id or a local folder.
"""
from __future__ import annotations

import os

# Guard against the Windows duplicate-OpenMP access violation (libiomp5) before torch loads.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from app.config import settings
from app.retrievers.base import Candidate


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        max_length: int = 512,
        batch_size: int = 16,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        resolved = device or settings.embed_device
        if resolved == "auto":
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = resolved
        self.max_length = max_length
        self.batch_size = batch_size
        self._torch = torch

        name = model_name or settings.reranker_model
        self._tokenizer = AutoTokenizer.from_pretrained(name)
        self._model = AutoModelForSequenceClassification.from_pretrained(name).to(resolved).eval()

    def _score(self, query: str, texts: list[str]) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            inputs = self._tokenizer(
                [query] * len(batch),
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with self._torch.no_grad():
                logits = self._model(**inputs).logits.view(-1).float().cpu()
            scores.extend(logits.tolist())
        return scores

    def rerank(self, query: str, candidates: list[Candidate], top_n: int) -> list[Candidate]:
        if not candidates:
            return []
        scores = self._score(query, [c.text for c in candidates])
        ordered = sorted(zip(candidates, scores, strict=True), key=lambda cs: cs[1], reverse=True)
        out: list[Candidate] = []
        for rank, (cand, score) in enumerate(ordered[:top_n], start=1):
            cand.score = float(score)
            cand.rank = rank
            out.append(cand)
        return out
