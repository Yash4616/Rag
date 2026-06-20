"""Optional cloud embedder: gemini-embedding-001 via google-genai.

NOT wired into the default pipeline — gemini-embedding-001 truncated output is 1536-dim,
which does not fit the vector(1024) column. Kept as an interface implementation per spec;
to A/B it you'd add a parallel 1536-dim column/table. Requires GEMINI_API_KEY.
"""
from __future__ import annotations

import numpy as np

from app.config import settings
from app.embedders.base import l2_normalize


class GeminiEmbedder:
    name = "gemini-embedding-001"

    def __init__(
        self, api_key: str | None = None, model: str = "gemini-embedding-001", dim: int = 1536
    ) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key or settings.gemini_api_key)
        self.model = model
        self.dim = dim

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import types

        resp = self._client.models.embed_content(
            model=self.model,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type, output_dimensionality=self.dim
            ),
        )
        arr = np.asarray([e.values for e in resp.embeddings], dtype=np.float32)
        # Truncated gemini dims must be re-normalized for cosine.
        return l2_normalize(arr)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], task_type="RETRIEVAL_QUERY")[0]
