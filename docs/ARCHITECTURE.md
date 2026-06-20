# Architecture

```
data/raw (PDF, md)
   │  loaders.py (PyMuPDF / text)
   ▼
chunker.py  ── token-aware recursive split (bge-m3 tokenizer, 900 tok / 15% overlap)
   ▼
embedders/  ── bge-m3 (1024d, sentence-transformers, GPU→CPU)   [provider-swappable]
   ▼
Postgres + pgvector  ── chunks(embedding vector(1024), ts tsvector), HNSW cosine
   ▼
retrievers/  ── dense (Phase 1)  → +BM25 +RRF(k=60) +CrossEncoder rerank (Phase 3)
   ▼
generate/  ── Ollama qwen2.5:7b, grounded + inline [#id] citations, explicit refusal
   ▼
FastAPI  /query  → answer + citations + retrieved chunks(scores)   → React/TS UI (Phase 5)
```

## Why these choices
- **Local-first via Ollama** — runs on the RTX 4050; the only cloud touch is the Gemini
  RAGAS judge during `make eval-generation`.
- **psycopg3 raw SQL, no ORM** — thin and readable; pgvector adapter binds numpy → `vector`.
- **Reranker is a sentence-transformers CrossEncoder**, not Ollama — Ollama exposes no
  rerank endpoint.
- **Evaluation is the product**: retrieval metrics (recall@k/MRR/NDCG, pure Python) and
  RAGAS generation metrics gate every upgrade. See [EVAL_LOG.md](EVAL_LOG.md).

## Runtime topology (local dev)
Postgres in Docker; Ollama native on host (GPU); FastAPI app native (GPU for embed/rerank).
A CPU-fallback `Dockerfile` exists for portability.
