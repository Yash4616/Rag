from __future__ import annotations

from app.config import settings
from app.embedders.base import Embedder


def get_embedder(provider: str | None = None) -> Embedder:
    provider = provider or settings.embed_provider
    if provider == "bge_m3":
        from app.embedders.bge_m3 import BGEM3Embedder

        return BGEM3Embedder(dim=settings.embed_dim)
    if provider == "ollama":
        from app.embedders.ollama import OllamaEmbedder

        return OllamaEmbedder(dim=settings.embed_dim)
    if provider == "gemini":
        from app.embedders.gemini import GeminiEmbedder

        return GeminiEmbedder()
    raise ValueError(f"Unknown embed_provider: {provider!r}")


__all__ = ["Embedder", "get_embedder"]
