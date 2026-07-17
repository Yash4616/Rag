# CLAUDE.md — project state & operating notes

Evaluation-driven, **100% local** RAG (Ollama + pgvector). This file is the working memory: what's
done, the hard-won runtime gotchas, how to run things, and what's next. Keep it current.

## What this is
Local RAG over a document corpus, built **evaluation-first**: every retrieval/generation change is
proven on a fixed labeled set before it's kept. No cloud at runtime. Thin own code (no LangChain for
the core pipeline). Full design: `docs/TECHNICAL.md`. Results: `docs/EVAL_REPORT.md` + `docs/EVAL_LOG.md`.

## Stack (pinned in requirements*.txt)
- Python 3.12, FastAPI (async, psycopg3 raw SQL — no ORM), Postgres + pgvector `0.8.3-pg17`, React+TS (Vite).
- Embeddings: **bge-m3 via Ollama** (default) | sentence-transformers `bge_m3` | gemini (optional).
- Retrieval: dense (HNSW cosine) → +BM25 (`bm25s`) +RRF(k=60) → rerank (top-50→5).
- Reranker: **cross-encoder `bge-reranker-v2-m3` (default, GPU)** | LLM (qwen2.5 pointwise). `RERANK_BACKEND`.
- Generation + LLM-reranker + eval judge: **Ollama `qwen2.5:7b`**.
- Eval: pure-Python recall@k/MRR/NDCG; generation metrics via local LLM judge (RAGAS was env-incompatible).

## Current corpus & numbers (2026-07-17)
- **Corpus: 5 ML books** in `data/raw/` (ML-Systems Vol1, Understanding ML, MLBOOK, + 2 small) →
  **1,721 chunks** after boilerplate stripping (24,286 repeated lines removed). (Earlier corpus was C++ handouts.)
- **Gold set:** `eval/datasets/goldset.jsonl`, **48 queries** (43 answerable: 36 factoid/5 paraphrase/2 multi-hop; 5 unanswerable), all validated against real chunk ids.
- **Retrieval (ALL, n=43):** dense R@1 .616 MRR .753 NDCG .799 (**best top-1/ranking**) · hybrid R@1 .407 MRR .620 (weakest alone — its job is widening the pool) · **hybrid+rerank R@3 .895 R@5 .942 R@10 .954 — best recall at every depth ≥3; ships because recall@5 is what feeds the generator.** Doubling the gold set 25→48 *flipped* the old "rerank wins every metric" headline (its n=22 R@1 edge was noise); dense's paraphrase blind spot (recall flat .40 all k) is what reranking rescues (.60/.80).
- **Generation (n=43, local qwen judge):** hybrid+rerank beats dense on **all** metrics — faith .670/.665, relevancy .926/.874, ctx-precision .754/.686, ctx-recall .716/.556, refusal 4/5 vs 2/5. Retrieval recall carries through to answers; refusal gate is the next hardening lever.

## ⚠️ Runtime gotchas (all fixed in code — do not regress)
1. **Windows + psycopg async** needs `WindowsSelectorEventLoopPolicy` (default ProactorEventLoop crashes). Set in `app/db.py` import.
2. **uvicorn CLI does NOT work on Windows** for this app (forces ProactorEventLoop). Run the API via **`python -m app.api.main`** (launcher drives `asyncio.run(Server.serve())`). `make dev` uses this.
3. **torch must be imported before pydantic** or you get a native access-violation (0xC0000005). Guarded `import torch` at the top of `eval/run_eval.py`, `app/api/main.py`, `app/ingest/pipeline.py`. Set `KMP_DUPLICATE_LIB_OK=TRUE` when running torch paths.
4. **sentence-transformers `CrossEncoder` segfaults** on this box → reranker reimplemented on **raw transformers** (`AutoModelForSequenceClassification`) in `app/rerank/cross_encoder.py`. Works.
5. **PDF text has NUL/control bytes** → `app/ingest/loaders.sanitize()` strips them (Postgres TEXT rejects 0x00).
6. **Network: HF large-file CDN is flaky** here (Xet). To fetch HF models use `curl -L -C - --retry-all-errors` into a local folder; the reranker lives in `models/bge-reranker-v2-m3/` and `RERANKER_MODEL` points there (offline at runtime). Ollama registry works fine.
7. **Docker Desktop + Ollama keep dropping** (machine sleep / being quit). Re-launch: `Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"` then `docker compose up -d`; Ollama via `ollama serve` (or the tray app). `restart: unless-stopped` is set on the db container. **Hardened in code** (2026-07-17): `with_retry` on every Ollama call (`app/ollama_client.py`), sync-connect + async pool-open retries (`app/db.py`), incremental batched ingest — a live Postgres restart mid-eval was survived in production. Also: **check `.env` before evals** — `OLLAMA_LLM_MODEL` once drifted to `gemma3:4b` and nearly published incomparable numbers.

## Run commands (Windows / PowerShell; use the venv python directly)
```powershell
docker compose up -d                                   # Postgres (wait for healthy)
ollama pull qwen2.5:7b ; ollama pull bge-m3             # one-time
.\.venv\Scripts\python.exe -m app.ingest.pipeline      # ingest data/raw -> chunks + BM25
.\.venv\Scripts\python.exe -m app.api.main             # API on :8000 (NOT uvicorn CLI)
cd frontend; npm install; npm run dev                  # UI on :5173
# eval (set $env:KMP_DUPLICATE_LIB_OK="TRUE"; $env:HF_HUB_OFFLINE="1" for cross-encoder):
.\.venv\Scripts\python.exe -m eval.run_eval --retrieval  --config hybrid_rerank
.\.venv\Scripts\python.exe -m eval.run_eval --generation --config hybrid_rerank
# authoring: eval.authoring search "q" --k 10  |  validate eval/datasets/goldset.jsonl
.\.venv\Scripts\python.exe -m pytest -q ; .\.venv\Scripts\ruff.exe check . ; mypy app eval
```
Config: all knobs in `app/config.py` / `.env` (copied from `.env.example`). Re-ingesting renumbers
chunk ids → **the gold set must be re-validated/re-authored after any re-ingest**.

## Done
Phases 1–5 (ingest → baseline harness → hybrid+rerank → citations+refusal+generation metrics → demo UI).
HF cross-encoder integrated + A/B'd. Boilerplate stripper. Migrated C++ → ML corpus. Gold set grown
25→48 (retrieval re-run on all 3 configs — flipped the reranker headline, see numbers above).
Hardening done: Ollama retry wrappers, incremental batched ingest (commit per 128-chunk batch),
DB connect + pool-open retries. 41 tests, ruff, mypy green; frontend builds; demo screenshot at `docs/demo.png`.

## Next steps (priority order) — all optional; core loop is CLOSED (2026-07-17)
1. **Quality:** relevance gate before generation to harden refusal (dense refused only 2/5); structure-aware chunking (split on headings + title prefix); HyDE/query-expansion for paraphrase/multi-hop (weakest types); reranker ensemble (LLM+CE).
2. **Ship:** recorded demo GIF; optional Gemini RAGAS judge (less self-judge bias; needs key+network).
3. **Robustness nice-to-have:** stable content-hash chunk ids so re-ingest doesn't invalidate the gold set.
