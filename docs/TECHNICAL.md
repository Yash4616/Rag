# Technical Documentation — Local RAG

A precise, implementation-level description of the system: components, data flow, algorithms,
SQL, the evaluation methodology, design decisions, and the runtime bugs that were fixed.

- **Language / stack:** Python 3.12, FastAPI (async), PostgreSQL + pgvector, React + TypeScript (Vite).
- **Models (all local):** `bge-m3` (embeddings, 1024-d, via Ollama), `qwen2.5:7b` (generation + eval judge + fallback LLM reranker, via Ollama), `bge-reranker-v2-m3` (default cross-encoder reranker, raw transformers on GPU).
- **Design ethos:** thin, readable, own code for the core pipeline (no LangChain orchestration); libraries only for embeddings/reranker/eval primitives.

---

## 1. Architecture & data flow

```
                          INGEST (offline, batch)
 data/raw/*.pdf,*.md ──> loaders ──> chunker ──> embedder ──> Postgres(pgvector)
                         (PyMuPDF)   (token-aware  (bge-m3)        chunks table
                                      recursive)                   + BM25 index (per embed_model)

                          QUERY (online, async)
 question ──> RetrievalService ─────────────────────────────> Candidates ──> Generator ──> answer
                │  dense (pgvector HNSW cosine)                                (qwen2.5)    + [#id] citations
                │  + BM25 (bm25s)        ─┐                                                 + refusal contract
                │  + RRF fusion (k=60)    ├─ toggleable stages
                │  + rerank (top-50→5)   ─┘
                └─ FastAPI /query ──> React/TS UI (answer, citations, chunks+scores)

                          EVALUATION (offline)
 goldset.jsonl ──> run_eval ──> retrieval metrics (recall@k, MRR, NDCG; pure Python)
                            └──> generation metrics (faithfulness/relevancy/precision/recall; local LLM judge)
                            └──> appends to docs/EVAL_LOG.md
```

The query path is **fully asynchronous** (FastAPI + psycopg async pool). CPU/GPU-bound calls
(embedding, reranking, generation) are dispatched to threads via `asyncio.to_thread` so they don't
block the event loop. Ingestion is a **synchronous batch** job (simpler; no event loop).

---

## 2. Configuration (`app/config.py`)

A single `pydantic-settings` `Settings` object is the only configuration surface; every value is
overridable via environment / `.env` (case-insensitive). Notable fields:

| Field | Default | Meaning |
|---|---|---|
| `postgres_dsn` | `postgresql://rag:rag@localhost:5432/rag` | DB connection |
| `embed_provider` | `ollama` | `bge_m3` (sentence-transformers) \| `ollama` \| `gemini` |
| `embed_model` | `BAAI/bge-m3` | HF id or local path (bge_m3 provider) |
| `embed_dim` | `1024` | vector column dimensionality |
| `ollama_llm_model` | `qwen2.5:7b` | generator + LLM reranker + judge |
| `ollama_embed_model` | `bge-m3` | embedder when `embed_provider=ollama` |
| `top_k_dense` / `top_k_bm25` | `50` / `50` | first-stage candidate pool sizes |
| `rrf_k` | `60` | RRF constant |
| `rerank_top_n` | `5` | final context size |
| `rerank_backend` | `cross_encoder` | `cross_encoder` (HF) \| `ollama` (local LLM) |
| `rerank_pool` | `20` | candidates the LLM reranker scores |
| `use_hybrid` / `use_rerank` | `false` / `false` | API-time stage toggles |
| `chunk_tokens` / `chunk_overlap` | `900` / `135` | chunk budget / overlap |
| `hnsw_ef_search` | `100` | pgvector HNSW search breadth |

The shipped `.env` (copied from `.env.example`) selects `EMBED_PROVIDER=ollama` (embeddings without
any HF download) and `RERANK_BACKEND=cross_encoder` — the eval-winning reranker — with
`RERANKER_MODEL` pointable at a local weights folder (`models/bge-reranker-v2-m3`) so runtime stays
HF-offline. On a network that cannot fetch the weights at all, `RERANK_BACKEND=ollama` switches to
the HF-free LLM reranker.

---

## 3. Database layer

### 3.1 Schema (`db/schema.sql`)

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE chunks (
    id           BIGSERIAL PRIMARY KEY,
    doc_id       TEXT     NOT NULL,           -- path relative to data/raw, forward-slashed
    source_path  TEXT     NOT NULL,
    chunk_index  INTEGER  NOT NULL,
    text         TEXT     NOT NULL,
    embedding    vector(1024),
    token_count  INTEGER  NOT NULL DEFAULT 0,
    embed_model  TEXT     NOT NULL DEFAULT 'bge-m3',   -- A/B key (bge-m3 vs mxbai-embed-large ...)
    ts           tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (embed_model, doc_id, chunk_index)
);

CREATE INDEX chunks_embedding_hnsw ON chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX chunks_ts_gin      ON chunks USING gin (ts);
CREATE INDEX chunks_doc_id      ON chunks (doc_id);
CREATE INDEX chunks_embed_model ON chunks (embed_model);
```

Design notes:
- **`vector(1024)`** is under pgvector's 2000-dim HNSW limit, so no `halfvec` is needed. (If a
  3072-dim model like `gemini-embedding-001` were used, it'd be truncated to ≤1536 or stored as `halfvec`.)
- **HNSW with `vector_cosine_ops`**, `m=16`, `ef_construction=64`. Query-time recall/latency is tuned
  by `hnsw.ef_search` (default 100), set per session before the ANN query.
- **`embed_model` column** lets the Phase-3 embedder A/B (e.g. bge-m3 vs mxbai-embed-large, both
  1024-d) coexist in one table. Retrieval filters `WHERE embed_model = …`; pgvector 0.8 iterative
  index scans keep recall under that filter.
- **`ts` tsvector** (generated, `english`) + GIN index gives an optional native FTS comparison point.
- Schema is **idempotent** (`IF NOT EXISTS`), auto-applied on first container init and re-runnable via
  `make db-migrate`.

### 3.2 Connection management (`app/db.py`)

- **Async (API):** `psycopg_pool.AsyncConnectionPool` with:
  - `configure=register_vector_async` — registers the pgvector adapter on each connection so numpy
    arrays bind directly to `vector` columns.
  - `check=AsyncConnectionPool.check_connection` — validates (and transparently reconnects) a
    connection on checkout.
  - `max_idle=30.0` — recycles idle connections.
- **Sync (ingest):** `sync_connection()` context manager → `psycopg.connect` + `register_vector`.
- **Windows event-loop fix (critical):** psycopg's async mode is incompatible with Windows'
  default `ProactorEventLoop`. `app/db.py` installs `WindowsSelectorEventLoopPolicy` at import time:
  ```python
  if sys.platform == "win32":
      asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
  ```

---

## 4. Ingestion (`app/ingest/`)

### 4.1 Loaders (`loaders.py`)

`load_documents(raw_dir)` walks `data/raw/` recursively, accepts `.pdf/.md/.markdown/.txt`, extracts
text (PDF via **PyMuPDF** `page.get_text("text")`; others read as UTF-8 with `errors="ignore"`), and
returns `Document(doc_id, source_path, text)` where `doc_id` is the forward-slashed path relative to
`data/raw`. Empty documents are skipped.

### 4.2 Token-aware recursive chunker (`chunker.py`)

The chunker is **own code** (no LangChain). Token counting is **injected** so the chunker is unit-testable
without loading a model.

**Token counters:**
- `make_bge_m3_token_counter(model)` — uses the bge-m3 `AutoTokenizer`; exact subword counts.
- `make_approx_token_counter()` — dependency-free proxy `len(re.findall(r"\w+|[^\w\s]", text))`
  (words + punctuation as tokens). Used automatically for non-HF providers / when HF is unreachable,
  so ingest never blocks on a HuggingFace download. Slightly **over**counts → chunks stay safely under
  budget.

**Algorithm** (`Chunker(max_tokens, overlap, token_counter, separators)`):

1. **Recursive split** (`_split`): given separator hierarchy `["\n\n", "\n", ". ", " ", ""]`, recurse:
   - if `count(text) <= max_tokens`, return `[text]` (atom fits);
   - else split on the current separator (re-attaching the separator to keep text fidelity); for each
     piece that fits, keep it; for pieces still too large, recurse with the next finer separator;
   - the `""` separator triggers `_hard_split` — a last-resort character slice for an atom with no usable
     separators (`approx_chars = len(text)*max_tokens/count(text)`).
2. **Greedy merge with overlap** (`split`): accumulate consecutive pieces into a chunk until adding the
   next would exceed `max_tokens`; flush the chunk, then seed the next chunk with an **overlap tail**
   (`_overlap_tail`) — the trailing pieces of the just-flushed chunk summing to ≈`overlap` tokens. This
   yields ~`overlap`-token overlap between adjacent chunks (default 135 ≈ 15% of 900).
3. Final chunks are `strip()`ed, empties dropped, and `chunk_index` renumbered `0..n`.

`overlap >= max_tokens` raises `ValueError`.

### 4.3 Ingest pipeline (`pipeline.py`)

`run_ingest()`:
1. `get_embedder()` (provider from config).
2. `load_documents()` → optional **boilerplate strip** (`clean.py`, see below) → chunk every doc →
   flat list of `(doc_id, source_path, chunk_index, text, token_count)`.
3. **Idempotent replace:** `DELETE FROM chunks WHERE embed_model = <name>`, committed first.
4. **Incremental batched embed + insert:** embed and `executemany`-INSERT in **128-chunk batches with
   a commit per batch** — memory stays bounded on large corpora, and a mid-run crash (Ollama/Postgres
   dropping) keeps all committed batches instead of losing every embedding. The first batch asserts
   embedding dim == `EMBED_DIM`.
5. **Build the BM25 index** over the just-written rows (`SELECT id, text ... ORDER BY id`) → persisted to
   `data/processed/bm25_index/<embed_model>/` with a `chunk_ids.json` mapping.

**Boilerplate stripper (`clean.py`)**: normalizes lines (lowercase, collapsed whitespace, digits
masked) and removes short lines (≤80 chars) that repeat across ≥40% of documents or ≥4× within one
document — page headers/footers/running titles. On the 5-book ML corpus it removed **24,286** lines;
skipped entirely for corpora of <3 documents. Unit-tested in `tests/test_clean.py`.

The token counter is chosen by `_build_token_counter()`: bge-m3 tokenizer for `embed_provider=bge_m3`
(falling back to approximate on any failure), else the approximate counter.

---

## 5. Embedders (`app/embedders/`)

**Interface** (`base.py`): a `Protocol`
```python
class Embedder(Protocol):
    name: str          # stored in chunks.embed_model; also the A/B key
    dim: int
    def embed_documents(self, texts: list[str]) -> np.ndarray   # (n, dim) float32, L2-normalized
    def embed_query(self, text: str) -> np.ndarray              # (dim,) float32, L2-normalized
```
All implementations **L2-normalize** (`l2_normalize`) so cosine distance is consistent across providers.

| Impl | Source | Notes |
|---|---|---|
| `BGEM3Embedder` | sentence-transformers `SentenceTransformer("BAAI/bge-m3")` | GPU if available else CPU; `normalize_embeddings=True` |
| `OllamaEmbedder` | Ollama `/api/embed` | **default**; batched (64); `name = model` (e.g. `bge-m3`) |
| `GeminiEmbedder` | `google-genai` `gemini-embedding-001` | optional; 1536-d (doesn't fit `vector(1024)`); kept as interface impl |

`get_embedder(provider)` is the factory (lazy imports so unused heavy deps never load).

---

## 6. Retrieval (`app/retrievers/`, `app/rerank/`)

A `Candidate` is `(chunk_id, score, text, doc_id, source_path, chunk_index, rank)`.

### 6.1 Dense (`dense.py`)

Query embedding runs in a thread; then:
```sql
SET hnsw.ef_search = <int>;
SELECT id, text, doc_id, source_path, chunk_index,
       1 - (embedding <=> %s) AS score          -- cosine similarity
FROM chunks
WHERE embed_model = %s
ORDER BY embedding <=> %s                        -- cosine distance (HNSW)
LIMIT %s;
```
`<=>` is pgvector's cosine **distance**; similarity = `1 - distance`. `rank` is assigned by result order.

### 6.2 Lexical BM25 (`bm25.py`)

- **`bm25s`** library. Tokenization: `bm25s.tokenize(texts, stopwords="en", stemmer=<PyStemmer|None>)`
  (English stemming when `PyStemmer` is available, same stemmer used at index and query time).
- **One index per `embed_model`** (because chunk **ids** differ across A/B models even though the text is
  identical), persisted under `data/processed/bm25_index/<embed_model>/` plus `chunk_ids.json` mapping
  the corpus order to real `chunks.id`.
- `retrieve(query, k)` → `[(chunk_id, score)]`, mapping bm25s corpus indices back to chunk ids; `k` is
  clamped to the corpus size.

### 6.3 RRF fusion (`hybrid_rrf.py`)

Pure function, no DB. For ranked id lists `L₁…Lₘ`:
```
score(id) = Σ_j  1 / (k + rank_j(id))            k = 60, rank is 1-based
```
Sorted by score desc, **ties broken by ascending chunk_id** for determinism. RRF is rank-based (not
score-based), so it robustly fuses heterogeneous scorers (cosine vs BM25) without score normalization.

### 6.4 Reranking (`app/rerank/`)

A `Reranker` `Protocol`: `rerank(query, candidates, top_n) -> list[Candidate]` (mutates `score`/`rank`).
Two interchangeable backends (`rerank_backend`):

- **`CrossEncoderReranker`** (`cross_encoder.py`) — **default.** `bge-reranker-v2-m3` on **raw
  transformers** (`AutoModelForSequenceClassification`, `max_length=512`, GPU→CPU fallback) — *not*
  the sentence-transformers `CrossEncoder` wrapper, which segfaults on this box (see §11). Weights
  load from a local folder (`RERANKER_MODEL=models/bge-reranker-v2-m3`, fetched once via
  `curl -L -C - --retry-all-errors`), so runtime is HF-offline (`HF_HUB_OFFLINE=1`).
- **`OllamaReranker`** (`ollama_reranker.py`) — HF-free fallback (`RERANK_BACKEND=ollama`).
  Pointwise LLM relevance: for each of the top `rerank_pool` (=20) fused candidates,
  prompt `qwen2.5:7b` to output a 0–10 relevance score (`num_predict=6`, temperature 0, passage truncated
  to 1200 chars), parsed via regex and clamped. Candidates are re-sorted by score; top-`n` returned.
  Slower than a cross-encoder (one LLM call per candidate) but fully local; no HF dependency.

> **Why not rerank via Ollama's native API?** Ollama exposes no rerank endpoint (only embeddings /
> generation), so a cross-encoder cannot be served through it. The LLM-as-reranker is the local substitute.

### 6.5 Orchestration (`service.py`)

`RetrievalService.retrieve(conn, query, top_k)` with independent toggles `use_hybrid`, `use_rerank`:

1. **dense-only fast path** (both off): `DenseRetriever.retrieve(top_k)`.
2. Otherwise build a candidate **pool**: dense `top_k_dense` (=50); if hybrid, also BM25 `top_k_bm25`
   (=50), fetching any BM25-only candidates' rows via `fetch_chunks_by_ids` (`WHERE embed_model=… AND id = ANY(…)`).
3. If hybrid, **RRF-fuse** the dense + BM25 rank lists; else keep dense order.
4. If rerank, **rerank** the top-`top_k_dense` of the ordered pool down to `top_k`; else slice `[:top_k]`.
5. Re-assign `rank = 1..n`.

`config_flags("dense"|"hybrid"|"hybrid_rerank"|"rerank")` maps the eval config names to `(use_hybrid, use_rerank)`.
`build_retrieval_service(use_hybrid, use_rerank, embedder)` wires the backends (lazy-loading BM25 index /
reranker only when needed). The API builds the service from `settings.use_hybrid/use_rerank`; the eval
harness builds it per config.

---

## 7. Generation (`app/generate/`)

### 7.1 Prompt contract (`prompt.py`)

- **System prompt** instructs: answer **only** from the numbered context; **ground every claim** and cite
  the supporting passage id(s) inline as `[#3]` / `[#3][#7]`; **no outside knowledge**; if the context is
  insufficient, reply with the **exact** refusal string:
  `"I don't have enough information to answer this based on the provided sources."`
- **Context block:** each candidate rendered as `[#<chunk_id>] (source: <doc_id>)\n<text>` — so the model's
  `[#id]` citations map directly back to retrieved chunk ids surfaced in the API/UI.

### 7.2 Generator (`ollama_llm.py`)

`OllamaGenerator.generate(messages)` → Ollama `chat` with `temperature=0.1`, `num_ctx=8192`. Synchronous
client; the async pipeline calls it via `asyncio.to_thread`.

### 7.3 Pipeline (`app/pipeline.py`)

`RAGPipeline(service, generator)`:
- `retrieve(conn, q, top_k)` → delegates to the service.
- `answer(conn, q, top_k=rerank_top_n)` → retrieve → `build_messages` → generate (in a thread) → `(answer, candidates)`.

---

## 8. API (`app/api/`) & frontend (`frontend/`)

### 8.1 FastAPI

- **Lifespan** (`main.py`): `open_pool()` → `get_embedder()` → `build_retrieval_service(settings…)` →
  `OllamaGenerator()` → `RAGPipeline` on `app.state`; `close_pool()` on shutdown.
- **CORS:** permissive (`*`) — local demo only (Vite dev server + cloudflared tunnel).
- **Endpoints** (`routes.py`):
  - `GET /health` → `{"status":"ok"}`.
  - `POST /query` `{question, top_k?}` → `QueryResponse {question, answer, refused, citations[], chunks[]}`.
    `citations` are parsed from the answer via regex `\[#(\d+)\]`; `refused` is true iff the exact refusal
    string is present; `chunks` carry `chunk_id, score (rounded), doc_id, source_path, chunk_index, text`.
  - `POST /ingest` → runs `run_ingest` in a thread.
- **Windows launch fix (critical):** the **uvicorn CLI cannot run this app on Windows** — `Server.run()`
  calls `setup_event_loop()` which forces a `ProactorEventLoop` *before* building the loop, clobbering the
  selector policy and breaking psycopg async. The app therefore ships a launcher (`run()` /
  `python -m app.api.main`) that sets the selector policy and drives uvicorn's coroutine itself:
  ```python
  asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
  asyncio.run(uvicorn.Server(uvicorn.Config("app.api.main:app", loop="asyncio")).serve())
  ```

### 8.2 React + TypeScript (Vite)

Minimal single-page UI (`frontend/src/`): a question box → `POST /query` (`api.ts`) → renders the answer
with **`[#id]` citations highlighted**, a **refused** badge, and each retrieved chunk with its score (cited
chunks outlined). Supports `?q=<question>` deep links (auto-submit) — used for headless screenshots.
`VITE_API_URL` (default `http://localhost:8000`) points the UI at the API or a tunnel URL.

---

## 9. Evaluation (`eval/`)

Evaluation is the core of the project: no retrieval/generation change is kept unless it's proven on a
fixed labeled set.

### 9.1 Gold set (`datasets/goldset.jsonl`, schema in `goldset.py`)

One JSON object per line:
```json
{"question": "...", "reference_answer": "...", "gold_doc_id": "paper.pdf",
 "gold_chunk_ids": [12, 13], "query_type": "factoid"}
```
`query_type ∈ {factoid, paraphrase, multi_hop, unanswerable}`. Unanswerable rows have empty
`gold_chunk_ids` and drive the refusal check. `GoldRecord.is_answerable` gates inclusion in retrieval metrics.

### 9.2 Authoring CLI (`authoring.py`)

- `search "<q>" --k N` — dense-search the ingested chunks so you can copy **real** `chunks.id` values.
- `validate <path>` — verifies every `gold_chunk_id` exists in the DB and matches its `gold_doc_id`,
  query types are valid, and unanswerable rows have no gold chunks. Exits non-zero on errors.
- `template <path>` — writes a starter file.

### 9.3 Retrieval metrics (`retrieval_metrics.py`, pure Python, no LLM)

For a ranked id list `R` and gold set `G` (binary relevance):
- **recall@k** = `|{g ∈ G : g ∈ R[:k]}| / |G|`
- **MRR** = `1 / rank_of_first_relevant` (0 if none)
- **NDCG@k** = `DCG@k / IDCG@k`, with `DCG@k = Σ_{i=1..k} 1/log2(i+1)` over positions holding a relevant id,
  and `IDCG@k = Σ_{i=1..min(|G|,k)} 1/log2(i+1)`.

`aggregate(rankings, ks=(1,3,5,10), ndcg_ks=(10,))` returns mean metrics over all queries (`statistics.fmean`).

### 9.4 Generation metrics (`generation_metrics.py`, local LLM judge)

> **Why not RAGAS?** `ragas==0.4.3` fails to import in this environment — it pulls
> `langchain_community.chat_models.vertexai.ChatVertexAI`, removed under the resolved `langchain-core 1.x`.
> Pinning a compatible LangChain 0.x stack is fragile and re-introduces the LangChain bloat the project
> avoids. With only a local judge available anyway, the four standard metrics are computed directly.

`LocalJudge` (Ollama `qwen2.5:7b`, temperature 0, `num_predict=6`) scores each metric via a rubric prompt
returning 0–10, normalized to 0–1 (`parse_0_10`, clamped):
- **faithfulness** — fraction of the answer's claims supported by the retrieved context.
- **answer_relevancy** — how directly the answer addresses the question.
- **context_precision** — how much of the retrieved context is relevant to the question.
- **context_recall** — whether the context covers the reference answer.

Definitions mirror RAGAS; the implementation is a transparent rubric judge. To use a stronger/independent
judge (Gemini, or RAGAS proper) on a networked machine, swap `LocalJudge`.

### 9.5 Harness (`run_eval.py`)

- `--retrieval --config {dense|hybrid|hybrid_rerank}` — for each answerable gold row, run the
  `RetrievalService` for that config, compute per-query metrics, aggregate **overall and per `query_type`**,
  print a table, and append to `docs/EVAL_LOG.md` (with `embed_model`, gold path, query count).
- `--generation --config <…>` — for each answerable row, run the full pipeline (retrieve + generate), score
  the four metrics with `LocalJudge`; for each unanswerable row, run generation and count refusals; append
  the metric table + refusal count.
- **Connection robustness:** both loops acquire a **fresh pooled connection per query** (`async with
  connection()`), so checkout-validation reconnects after the long LLM gaps between DB hits (see §11).

---

## 10. Pinned versions (verified at build time, June 2026)

`fastapi 0.137.2` · `pydantic 2.13.4` · `pydantic-settings` · `psycopg[binary] 3.3.4` · `psycopg-pool` ·
`pgvector 0.4.2` (Python) · `sentence-transformers 5.6.0` · `bm25s 0.2.12` · `ollama 0.6.2` ·
`pymupdf` · Postgres image `pgvector/pgvector:0.8.3-pg17`. Eval-only/optional: `google-genai 2.8.0`
(Gemini judge), `ragas 0.4.3` (currently env-incompatible — see §9.4). No SQLAlchemy (psycopg3 raw SQL).

---

## 11. Runtime bugs found & fixed

1. **psycopg async ✗ Windows ProactorEventLoop.** psycopg's async pool cannot run on Windows' default
   loop. Fix: install `WindowsSelectorEventLoopPolicy` at `app/db.py` import (covers the eval harness'
   `asyncio.run`).
2. **uvicorn CLI forces ProactorEventLoop.** `uvicorn`/`Server.run()` calls `setup_event_loop()` (Proactor
   on Windows) before building the loop, defeating the policy. Fix: a launcher (`python -m app.api.main`)
   that sets the selector policy and runs `asyncio.run(Server.serve())` itself. The uvicorn CLI is **not**
   a valid run command on Windows for this app; Makefile/README/report all use the launcher.
3. **DB connection abort under load.** During long LLM-heavy gaps between DB queries, Docker/Windows drop
   the idle TCP connection (`OperationalError 10053`). Fixes: pool `check=check_connection` (validate +
   reconnect on checkout), `max_idle=30s`, `restart: unless-stopped` on the Postgres container, and
   **per-query connection acquisition** in the eval loops (so a fresh, validated connection is used each query).
4. **HuggingFace file CDN firewall-blocked.** `us.aws.cdn.hf.co` (AWS CloudFront) is unreachable at the TCP
   layer on the deployment network (DNS resolves; port 443 refused) for every tool; `hf-mirror.com` is also
   unreachable. Fix: `bge-m3` embeddings via Ollama (zero HF at ingest/query), and the reranker weights
   fetched **once** with `curl -L -C - --retry-all-errors` into `models/bge-reranker-v2-m3/` — runtime
   then runs `HF_HUB_OFFLINE=1`. The `qwen2.5:7b` LLM reranker remains as a fully HF-free fallback.
5. **torch × pydantic import-order access violation (0xC0000005).** Importing torch *after* pydantic's
   native extensions crashes the process on this box. Fix: a guarded `import torch` at the very top of
   every torch-touching entrypoint (`eval/run_eval.py`, `app/api/main.py`, `app/ingest/pipeline.py`),
   plus `KMP_DUPLICATE_LIB_OK=TRUE` for the duplicate-OpenMP conflict.
6. **sentence-transformers `CrossEncoder` segfaults** (same access-violation class) even with correct
   import order. Fix: the reranker is reimplemented directly on raw `transformers`
   (`AutoModelForSequenceClassification` + sigmoid), which runs cleanly on GPU. §6.4.
7. **PDF NUL/control bytes.** Postgres `TEXT` rejects `0x00`; several PDFs contain NUL and control
   characters. Fix: `loaders.sanitize()` strips `[\x00-\x08\x0b\x0c\x0e-\x1f]` at load time.
8. **Local services drop mid-run** (Docker Desktop / Ollama quit or machine sleeps; long eval runs died
   repeatedly). Fixes: every Ollama call wrapped in `with_retry` (exponential backoff on
   connection-class errors, `app/ollama_client.py`); sync DB connect + async pool-open retries
   (`app/db.py`); **incremental batched ingest** (embed + insert + commit per 128-chunk batch) so a
   crash keeps completed work.

---

## 12. Resource & performance notes (6 GB GPU)

- The generator (`qwen2.5:7b` Q4 ≈ 4.7 GB), the embedder, and the reranker **cannot all be GPU-resident**
  simultaneously. Mitigations: corpus embedding is a one-time batch (load → embed → unload); at query time
  generation holds the LLM while embedding/reranking are short or CPU-friendly.
- The LLM reranker and the generation judge are **sequential LLM calls**, so a full generation-eval run is
  hundreds of calls / several minutes — fine for batch eval, not tuned for throughput.
- `hnsw.ef_search` (default 100) is the main retrieval recall/latency knob.

---

## 13. Limitations & future work

Current scale: **5 ML books → 1,721 chunks**, **48-query gold set** (43 answerable / 5 unanswerable).
Numbers in [EVAL_REPORT.md](EVAL_REPORT.md) / [EVAL_LOG.md](EVAL_LOG.md).

- **Per-type gold-set n is small.** 36 factoid queries give stable numbers, but 5 paraphrase and
  2 multi-hop are directional only — the ALL-query aggregates are the reliable headline. ~100 queries
  would tighten per-type confidence.
- **Self-judge bias.** The generation judge is the same model as the generator (`qwen2.5:7b` judging
  itself), which inflates relevancy and adds noise. Swap `LocalJudge` for an independent judge
  (Gemini / RAGAS) on a networked box for less biased absolute numbers; *relative* config comparisons
  are less affected since both configs face the same judge.
- **Refusal gate.** 1 of 5 unanswerable questions still gets answered under the best config (4/5
  refused; dense alone is 2/5). A retrieval-score threshold gate before generation is the highest-value
  next feature.
- **Chunk ids are not stable across re-ingests** (`BIGSERIAL`), so any re-ingest invalidates
  `gold_chunk_ids` and requires `authoring.py validate` / re-authoring. Content-hash chunk ids would
  make the gold set survive re-ingests.
- **Paraphrase/multi-hop retrieval** are the weakest query types; HyDE or query expansion is the
  standard lever to try next, and structure-aware chunking (split on headings, prefix titles) should
  help both.
- **Embedder A/B.** The `embed_model`-partitioned schema supports a second embedder side-by-side;
  only bge-m3 has been evaluated on the current corpus.
