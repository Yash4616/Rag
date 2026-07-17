# Local RAG — evaluation-driven (Ollama + pgvector)

A portfolio-grade Retrieval-Augmented Generation system, built **evaluation-first**: every
retrieval/generation change is proven with numbers on a fixed labeled set before it's kept.
Runs **100% locally** on a 6 GB GPU via Ollama — no cloud dependency.

> Status: **Phases 1–5 complete with measured numbers** on a 5-book ML corpus (1,721 chunks) and a
> 48-query validated gold set — see [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md) (headline) and
> [docs/EVAL_LOG.md](docs/EVAL_LOG.md) (raw, append-only). Best config `hybrid+rerank`:
> recall@5 0.94 / recall@10 0.95 (n=43); dense baseline holds best top-1 (R@1 0.62, MRR 0.75).

## Stack
- **Generation:** Ollama `qwen2.5:7b` (grounded answers, inline `[#id]` citations, explicit refusal)
- **Embeddings:** `bge-m3` (1024-d) — **via Ollama by default** (no HuggingFace download)
- **Store:** PostgreSQL + pgvector 0.8, HNSW cosine
- **Retrieval:** dense → +BM25 (`bm25s`) +RRF(k=60) → +rerank (top-50→5)
- **Reranker:** cross-encoder `bge-reranker-v2-m3` by default (raw transformers, GPU); LLM reranker on `qwen2.5:7b` as a no-HF fallback (`RERANK_BACKEND=ollama`)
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
> The default `.env` uses Ollama for embeddings (`EMBED_PROVIDER=ollama` — no HF download) and the
> cross-encoder reranker (`RERANK_BACKEND=cross_encoder`), which needs the `bge-reranker-v2-m3`
> weights from HuggingFace (or a local folder via `RERANKER_MODEL=models/bge-reranker-v2-m3`,
> downloadable with `curl -L -C - --retry-all-errors`). On a network that can't reach HF at all,
> set `RERANK_BACKEND=ollama` to use the LLM reranker — fully HF-free, measurably close behind.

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
.\.venv\Scripts\python.exe -m pytest -q     # 41 tests (chunker, cleaner, prompt, metrics, RRF, judges, retry)
.\.venv\Scripts\ruff.exe check .
```

## Phases
1. Naive dense end-to-end · 2. Labeled gold set + retrieval harness (baseline) ·
3. Hybrid (BM25+RRF) + rerank · 4. Citations + generation metrics + refusal ·
5. Local demo UI + report.

**The story — what/why/constraints/findings: [docs/ABOUT.md](docs/ABOUT.md)** ·
Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Technical deep-dive:
[docs/TECHNICAL.md](docs/TECHNICAL.md) · Results: [docs/EVAL_LOG.md](docs/EVAL_LOG.md) ·
Report: [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md).
