# Architecture

```
data/raw (PDF, md)
   │  loaders.py (PyMuPDF / text; NUL-byte sanitization)
   ▼
clean.py    ── cross-document boilerplate stripper (headers/footers; 24,286 lines removed)
   ▼
chunker.py  ── token-aware recursive split (900 tok / 15% overlap), own code
   ▼
embedders/  ── bge-m3 (1024-d) via Ollama  [provider-swappable: sentence-transformers | gemini]
   ▼
Postgres + pgvector  ── chunks(embedding vector(1024), ts tsvector), HNSW cosine
   ▼            └── incremental batched insert (commit per 128-chunk batch)
retrievers/  ── dense (Phase 1) → +BM25 +RRF(k=60) (Phase 3) → rerank top-50→5
   ▼               reranker: bge-reranker-v2-m3 cross-encoder (raw transformers, GPU)
generate/  ── Ollama qwen2.5:7b, grounded + inline [#id] citations, explicit refusal
   ▼
FastAPI  /query  → answer + citations + retrieved chunks(scores)   → React/TS UI (Phase 5)
```

## Why these choices
- **100% local via Ollama** — everything (embeddings, generation, reranking, eval judge) runs on
  a 6 GB RTX 4050; **zero cloud at runtime and zero cloud in eval**. The only cloud-touching code
  is an optional Gemini *embedder* implementation (unused by default; the eval judge is local and
  swappable for a cloud judge as a contained change).
- **psycopg3 raw SQL, no ORM** — thin and readable; pgvector adapter binds numpy → `vector`.
- **Reranker on raw `transformers`** (`AutoModelForSequenceClassification`), not Ollama and not
  sentence-transformers: Ollama exposes no rerank endpoint, and the sentence-transformers
  `CrossEncoder` wrapper segfaults on this machine (TECHNICAL §11). An LLM-reranker fallback
  (`qwen2.5:7b` pointwise) covers networks that can't fetch HF weights at all.
- **Evaluation is the product**: retrieval metrics (recall@k/MRR/NDCG, pure Python) and four
  generation metrics (local `qwen2.5:7b` rubric judge) gate every upgrade. See [EVAL_LOG.md](EVAL_LOG.md).

## Runtime topology (local dev)
Postgres in Docker (`restart: unless-stopped`); Ollama native on host (GPU); FastAPI app native
(GPU for reranking). A CPU-fallback `Dockerfile` exists for portability. All Ollama and DB calls
carry retry wrappers — the local services drop often enough that this is load-bearing (TECHNICAL §11).
