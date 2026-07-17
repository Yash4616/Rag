# Evaluation Report — Local RAG

A retrieval-augmented generation system built **evaluation-first**: every retrieval and generation
change is measured on a fixed labeled set before it's kept. Runs **100% locally** (no cloud
dependency) on a 6 GB GPU.

## 1. System at a glance
```
PDFs/markdown → boilerplate strip → token-aware chunking (~900 tok / 15% overlap)
  → bge-m3 embeddings (1024-d, via Ollama) → Postgres + pgvector (HNSW cosine)
  → retrieval: dense → +BM25 +RRF(k=60) → +rerank (top-50→5)
  → generation: qwen2.5:7b, grounded answers with inline [#id] citations + refusal
  → FastAPI + React/TS demo UI
```
Architecture: [ARCHITECTURE.md](ARCHITECTURE.md) · deep-dive: [TECHNICAL.md](TECHNICAL.md) ·
raw log: [EVAL_LOG.md](EVAL_LOG.md).

## 2. Corpus & method
- **Corpus:** 5 ML books/papers (Machine-Learning-Systems Vol1, Understanding ML Theory & Algorithms,
  MLBOOK, + 2 small) → **1,721 chunks** after boilerplate stripping (**24,286** repeated header/footer
  lines removed).
- **Gold set:** 48 queries — 43 answerable (36 factoid, 5 paraphrase, 2 multi-hop) + 5 unanswerable —
  every `gold_chunk_id` validated against real ingested chunks.
- **Stack (all local):** bge-m3 embeddings (Ollama) · pgvector HNSW cosine · `bm25s` + RRF(k=60) ·
  cross-encoder `bge-reranker-v2-m3` (GPU) reranker (LLM reranker also available) · `qwen2.5:7b`
  generator · retrieval metrics in pure Python · generation metrics via a local `qwen2.5:7b` judge
  (RAGAS 0.4.3 was import-incompatible with the resolved langchain-core 1.x).

## 3. Results

### Retrieval (43 answerable queries; bge-m3 embeddings)
| config | recall@1 | recall@3 | recall@5 | recall@10 | MRR | NDCG@10 |
|---|---|---|---|---|---|---|
| dense (baseline) | **0.616** | 0.860 | 0.884 | 0.930 | **0.753** | **0.799** |
| hybrid (BM25+RRF) | 0.407 | 0.791 | 0.860 | 0.919 | 0.620 | 0.687 |
| hybrid + rerank (cross-encoder) | 0.570 | **0.895** | **0.942** | **0.954** | 0.729 | 0.783 |

Two different winners: **dense** leads top-1 ranking (R@1, MRR, NDCG@10); **hybrid + rerank** leads
recall at every depth that feeds the generator (recall@3/5/10). The shipped config is hybrid + rerank —
see Findings for why recall@5, not R@1, is the metric that matters for RAG.

### Generation (43 answerable + 5 unanswerable; local qwen2.5:7b judge)
| config | faithfulness | answer_relevancy | context_precision | context_recall | refusal |
|---|---|---|---|---|---|
| dense | 0.665 | 0.874 | 0.686 | 0.556 | 2/5 |
| **hybrid + rerank** | **0.670** | **0.926** | **0.754** | **0.716** | **4/5** |

Hybrid + rerank wins **every** generation metric — the retrieval recall advantage carries straight
through to answer quality, and the effect is largest exactly where retrieval predicts it:
context_recall (+0.16) and refusal (4/5 vs 2/5).

## 4. Findings
- **Dense is the strongest top-1 retriever** (R@1 0.616, MRR 0.753, NDCG@10 0.799 — best of the three).
  bge-m3 puts the exact gold chunk first more often than any other config, carried by factoid queries
  (factoid R@1 0.667).
- **BM25/hybrid trades top-1 for coverage.** RRF fusion *lowers* R@1 (0.616→0.407 — lexical hits crowd
  rank 1) while keeping recall competitive (recall@10 0.919). On its own it's the weakest config here;
  its real job is to widen the candidate pool that reranking then reorders.
- **The cross-encoder reranker wins recall@k for every k≥3** (R@3 0.895, R@5 0.942, R@10 0.954 — best
  at each depth). It takes hybrid's wider net and reorders it so more gold chunks land in the top-5 the
  generator actually reads, at a small cost to top-1/MRR versus pure dense.
- **Reranking rescues paraphrase — dense's blind spot.** Dense paraphrase recall is *flat at 0.40
  across all k*: it either ranks the paraphrase gold #1 or misses it entirely (3 of 5 never reach
  top-10). Hybrid+rerank lifts paraphrase to R@1 0.60 / R@3 0.80 — the clearest single-type win and the
  strongest argument for keeping the rerank stage.
- **Which config ships: hybrid + rerank.** For a RAG generator the metric that matters is "is the gold
  chunk in the top-5 context window" — recall@5 — where rerank leads 0.942 vs dense 0.884. Dense's R@1
  edge doesn't help a generator that reads five chunks.
- **Better retrieval carries through to generation — confirmed at 48-q:** hybrid+rerank beats dense on
  all four judge metrics, with the biggest gaps in context_recall (0.556→0.716) and answer_relevancy
  (0.874→0.926). The retrieval-side recall@5 advantage (0.884→0.942) is visible in the generated
  answers, which is the whole thesis of the pipeline.
- **Refusal is the soft spot:** dense refused only 2/5 out-of-corpus questions (tangentially-related
  chunks tempt the model into answering); reranking's cleaner context lifts it to 4/5, but one
  unanswerable still slipped through. A retrieval-score relevance gate before generation is the
  clear next hardening step.

> **Why the bigger gold set mattered.** On the earlier 22-query set the reranker appeared to win R@1
> too (0.659 vs dense 0.636). At 43 queries that edge disappears — it was noise — and the durable
> picture emerges: dense owns top-1/MRR/NDCG, the reranker owns recall@k and paraphrase. Doubling the
> gold set didn't just tighten the numbers, it *flipped a headline conclusion*. That is the whole
> argument for measuring rather than assuming.
>
> **A note from a prior corpus (instructive).** An earlier run on a tiny 40-chunk C++ handout set
> showed recall@5/@10 saturating at 1.0, where the LLM reranker edged the cross-encoder (R@1 0.77 vs
> 0.67). Corpus size *and* gold-set size both move the verdict — exactly why every config here is run,
> not guessed.

## 5. Honest limitations
- **Modest gold set.** 43 answerable / 5 unanswerable (doubled from 25). Per-type n is still small
  (2 multi-hop, 5 paraphrase), so type-level numbers are directional — the ALL-query metrics are the
  reliable ones. ~100 queries would tighten per-type confidence.
- **Self-judge bias.** The generation judge is the same local model family as the generator, which
  inflates relevancy and adds noise. No independent judge is implemented; `LocalJudge` is a small,
  cleanly-swappable class, so adding a Gemini/RAGAS judge on a networked machine is a contained change.
- **Refusal robustness.** 2/5 on dense, 4/5 with reranking (see findings) — needs a relevance
  threshold / gate before generation to close the gap.
- **Boilerplate stripping is heuristic.** It removed 24,286 short repeated lines generically (no
  corpus-specific rules); it can occasionally drop a short repeated heading. Content was verified intact.
- **Latency.** On 6 GB VRAM the LLM judge is sequential; a full generation-eval config
  (43 answered + judged, 5 refusal checks) takes ~30 minutes.

## 6. Engineering notes (Windows / local)
Non-obvious fixes that make the local stack run: psycopg async needs `WindowsSelectorEventLoopPolicy`;
the uvicorn CLI forces an incompatible loop so the app launches via `python -m app.api.main`; torch
must be imported before pydantic (else a native access-violation); the sentence-transformers
`CrossEncoder` segfaults so the reranker runs on raw transformers; PDF NUL bytes are sanitized for
Postgres; Ollama calls retry transient drops. Details in [TECHNICAL.md](TECHNICAL.md) §11.

## 7. Reproduce
```bash
docker compose up -d
ollama pull qwen2.5:7b && ollama pull bge-m3
cp .env.example .env
python -m app.ingest.pipeline
python -m eval.run_eval --retrieval  --config hybrid_rerank
python -m eval.run_eval --generation --config hybrid_rerank
```
Demo UI: `python -m app.api.main` + `cd frontend && npm install && npm run dev`.
