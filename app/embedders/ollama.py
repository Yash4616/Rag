"""Local embedder via Ollama (default mxbai-embed-large, 1024-dim) for the Phase-3 A/B.

Shares the vector(1024) schema with bge-m3. `name` is set to the model id so rows are
kept separate via chunks.embed_model.
"""
from __future__ import annotations

import numpy as np

from app.config import settings
from app.embedders.base import l2_normalize


class OllamaEmbedder:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        dim: int = 1024,
        batch_size: int = 64,
    ) -> None:
        import ollama

        self._client = ollama.Client(host=host or settings.ollama_host)
        self.model = model or settings.ollama_embed_model
        self.name = self.model
        self.dim = dim
        self.batch_size = batch_size

    def _embed(self, texts: list[str]) -> np.ndarray:
        from app.ollama_client import with_retry

        resp = with_retry(lambda: self._client.embed(model=self.model, input=texts))
        return l2_normalize(np.asarray(resp["embeddings"], dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        batches = [
            self._embed(texts[i : i + self.batch_size])
            for i in range(0, len(texts), self.batch_size)
        ]
        return np.vstack(batches)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]
