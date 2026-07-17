from __future__ import annotations

try:  # preload torch before pydantic native exts (Windows access-violation fix)
    import torch  # noqa: F401
except ModuleNotFoundError:
    pass

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import settings
from app.db import close_pool, open_pool
from app.embedders import get_embedder
from app.generate.ollama_llm import OllamaGenerator
from app.pipeline import RAGPipeline
from app.retrievers.service import build_retrieval_service


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    await open_pool()
    embedder = get_embedder()  # loads bge-m3 into GPU/CPU at startup
    service = build_retrieval_service(
        use_hybrid=settings.use_hybrid, use_rerank=settings.use_rerank, embedder=embedder
    )
    generator = OllamaGenerator()
    app.state.pipeline = RAGPipeline(service, generator)
    try:
        yield
    finally:
        await close_pool()


app = FastAPI(title="Local RAG", version="0.1.0", lifespan=lifespan)


def run(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Run via `python -m app.api.main`.

    On Windows, `uvicorn.run()`/`Server.run()` call `setup_event_loop()` which forces a
    ProactorEventLoop — incompatible with psycopg's async pool. We instead drive uvicorn's
    `serve()` coroutine inside our own SelectorEventLoop.
    """
    import asyncio
    import sys

    import uvicorn

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    config = uvicorn.Config("app.api.main:app", host=host, port=port, loop="asyncio")
    asyncio.run(uvicorn.Server(config).serve())


if __name__ == "__main__":
    run()

# Permissive CORS — local demo only (Vite dev server + cloudflared tunnel).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
