"""Central config. Every knob here is set via environment / .env (see .env.example)."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    # Postgres
    postgres_dsn: str = "postgresql://rag:rag@localhost:5432/rag"

    # Embeddings
    embed_provider: str = "bge_m3"  # bge_m3 | ollama | gemini
    embed_model: str = "BAAI/bge-m3"
    embed_dim: int = 1024
    embed_device: str = "auto"  # auto | cuda | cpu

    # Ollama (generation runs locally on host for GPU access)
    ollama_host: str = "http://localhost:11434"
    ollama_llm_model: str = "qwen2.5:7b"  # matches `ollama list`; this tag is instruct-tuned
    ollama_embed_model: str = "mxbai-embed-large"
    gen_temperature: float = 0.1
    gen_num_ctx: int = 8192

    # Retrieval / pipeline toggles
    top_k_dense: int = 50
    top_k_bm25: int = 50
    rrf_k: int = 60
    rerank_top_n: int = 5
    use_hybrid: bool = False  # Phase 3
    use_rerank: bool = False  # Phase 3
    hnsw_ef_search: int = 100

    # Chunking
    chunk_tokens: int = 900
    chunk_overlap: int = 135
    strip_boilerplate: bool = True  # remove repeated header/footer/banner lines before chunking

    # Reranker (Phase 3)
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_backend: str = "cross_encoder"  # cross_encoder (HF) | ollama (local LLM, no HF)
    rerank_pool: int = 20  # candidates the LLM reranker scores (ollama backend)

    # Eval judge (Gemini) — used only by `make eval-generation`
    gemini_api_key: str = ""
    gemini_judge_model: str = "gemini-2.5-flash"

    # Paths
    data_raw_dir: str = "data/raw"
    data_processed_dir: str = "data/processed"

    @property
    def bm25_index_dir(self) -> str:
        return f"{self.data_processed_dir}/bm25_index"


settings = Settings()
