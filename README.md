# Local RAG — evaluation-driven (Ollama + pgvector)

A portfolio-grade Retrieval-Augmented Generation system, built **evaluation-first**: every
retrieval/generation change is proven with numbers on a fixed labeled set before it's kept.
Runs **100% locally** on a 6 GB GPU via Ollama — no cloud dependency.

> Status: **Phases 1–4 complete with measured numbers** (see [docs/EVAL_LOG.md](docs/EVAL_LOG.md)
> and [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md)); Phase 5 demo UI included.

## Stack
- **Generation:** Ollama `qwen2.5:7b` (grounded answers, inline `[#id]` citations, explicit refusal)
- **Embeddings:** `bge-m3` (1024-d) — **via Ollama by default** (no HuggingFace download)
- **Store:** PostgreSQL + pgvector 0.8, HNSW cosine
- **Retrieval:** dense → +BM25 (`bm25s`) +RRF(k=60) → +rerank (top-50→5)
- **Reranker:** LLM reranker on `qwen2.5:7b` by default (HF cross-encoder path preserved for networks that can reach HF)
- **API/UI:** FastAPI (async psycopg3) + React/TS (Vite)
- **Eval:** recall@k / MRR / NDCG (pure Python) + 4 generation metrics via a local LLM judge

## Prerequisites
- Python 3.12, Docker Desktop, [Ollama](https://ollama.com).
- Pull the models (Ollama registry — works even where HuggingFace's CDN is blocked):
  ```bash
  ollama pull qwen2.5:7b
  ollama pull bge-m3
  ```

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env        # already configured for the fully-local path
docker compose up -d               # Postgres + pgvector (schema auto-applies)
```
> The default `.env` uses Ollama for embeddings (`EMBED_PROVIDER=ollama`) and the LLM reranker
> (`RERANK_BACKEND=ollama`), so **no HuggingFace / torch download is required**. To use the
> canonical sentence-transformers `bge-m3` + cross-encoder instead (needs HF reachable), set
> `EMBED_PROVIDER=bge_m3` and `RERANK_BACKEND=cross_encoder`, or point them at local model folders.

## Run
```powershell
# 1) Index your corpus (drop PDFs / markdown into data/raw/ first)
.\.venv\Scripts\python.exe -m app.ingest.pipeline

# 2) API  (launcher sets the Windows SelectorEventLoop psycopg needs — don't use the uvicorn CLI on Windows)
.\.venv\Scripts\python.exe -m app.api.main

# 3) Demo UI (separate terminal)
cd frontend
npm install
npm run dev            # http://localhost:5173  → ask a question, see answer + citations + chunks
```
Ask via API directly:
```powershell
Invoke-RestMethod -Uri http://localhost:8000/query -Method Post -ContentType 'application/json' `
  -Body '{"question":"a question your corpus answers"}' | ConvertTo-Json -Depth 6
```

### Share a live demo (no Cloud Run)
```bash
cloudflared tunnel --url http://localhost:8000      # public URL for the API
# point the UI at it: frontend/.env.local -> VITE_API_URL=https://<your>.trycloudflare.com
```

## Evaluate
```powershell
# Author + validate the gold set against ingested chunks
.\.venv\Scripts\python.exe -m eval.authoring search "your question" --k 10
.\.venv\Scripts\python.exe -m eval.authoring validate eval/datasets/goldset.jsonl

# Retrieval metrics (recall@k / MRR / NDCG@10) → docs/EVAL_LOG.md
.\.venv\Scripts\python.exe -m eval.run_eval --retrieval --config dense
.\.venv\Scripts\python.exe -m eval.run_eval --retrieval --config hybrid
.\.venv\Scripts\python.exe -m eval.run_eval --retrieval --config hybrid_rerank

# Generation metrics + refusal count (local judge) → docs/EVAL_LOG.md
.\.venv\Scripts\python.exe -m eval.run_eval --generation --config hybrid_rerank
```

## Test
```powershell
.\.venv\Scripts\python.exe -m pytest -q     # 34 tests (chunker, prompt, metrics, RRF, judges)
.\.venv\Scripts\ruff.exe check .
```

## Phases
1. Naive dense end-to-end · 2. Labeled gold set + retrieval harness (baseline) ·
3. Hybrid (BM25+RRF) + rerank · 4. Citations + generation metrics + refusal ·
5. Local demo UI + report.

Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Technical deep-dive:
[docs/TECHNICAL.md](docs/TECHNICAL.md) · Results: [docs/EVAL_LOG.md](docs/EVAL_LOG.md) ·
Report: [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md).
