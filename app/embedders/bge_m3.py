"""Primary embedder: BAAI/bge-m3 dense (1024-dim) via sentence-transformers.

One-time corpus embedding is a batch job; GPU if available, CPU fallback otherwise.
"""
from __future__ import annotations

import numpy as np

from app.config import settings
from app.embedders.base import l2_normalize


class BGEM3Embedder:
    name = "bge-m3"

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        dim: int = 1024,
        batch_size: int = 16,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        resolved = device or settings.embed_device
        if resolved == "auto":
            try:
                import torch

                resolved = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                resolved = "cpu"
        self.device = resolved
        self.dim = dim
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name or settings.embed_model, device=resolved)

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 256,
        )
        return l2_normalize(vecs.astype(np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]
