# About this project

*The what, how, and why — including the constraints, the failures, and what the numbers actually
say. Written to be read by a reviewer in ten minutes.*

---

## What this is

A Retrieval-Augmented Generation system over a corpus of machine-learning textbooks, built
**evaluation-first**: a fixed, hand-labeled query set is the gatekeeper, and no retrieval or
generation change is kept unless it moves measured numbers. It runs **100% locally** — embeddings,
retrieval, reranking, generation, and even the evaluation judge all execute on one consumer laptop
(RTX 4050, 6 GB VRAM). No API keys, no cloud calls, no external services at runtime or in eval.

The interesting part is not that it's a RAG pipeline — it's *how each stage earned its place*.

## Why build it this way

Most RAG tutorials wire together a framework, eyeball a few answers, and declare success. The
premise here is the opposite: **retrieval quality is a measurement problem**. If you can't say
"reranking moved recall@5 from 0.884 to 0.942 on 43 labeled queries," you don't know whether your
pipeline is better than a naive one — you're assuming.

That premise got tested in a way I didn't plan. On the first 25-query gold set, the cross-encoder
reranker appeared to win **every** metric, and that was the headline for a while. When the gold set
was doubled to 48 queries, the reranker's top-1 advantage **evaporated** — it was noise. The durable
truth: dense retrieval is the best top-1 ranker (R@1 0.616, MRR 0.753), while the reranker wins
recall at every deeper cut (recall@5 0.942) — which is what actually matters when a generator reads
five chunks. A conclusion I was ready to publish was flipped by more data. That is the whole
argument for the method, demonstrated on my own project.

## Constraints, and what they forced

Every constraint below shaped the architecture in a way you can point at in the code.

1. **6 GB of VRAM.** The 7B generator (Q4, ≈4.7 GB) can't share the GPU with an embedder and a
   reranker simultaneously. Ingest is a one-time batch (load → embed → release); at query time the
   LLM stays resident while the reranker runs briefly or falls back to CPU. Model choice
   (`qwen2.5:7b` quantized, `bge-m3` at 1024-d) is dictated by this budget.
2. **HuggingFace's large-file CDN was TCP-blocked on my network.** Not slow — unreachable (DNS
   resolved, port 443 refused). This forced the fully-Ollama path: `bge-m3` embeddings served by
   Ollama's registry (which worked), and the reranker weights fetched once with
   `curl -C - --retry-all-errors` into a local folder, after which runtime runs `HF_HUB_OFFLINE=1`.
   An LLM-reranker fallback exists for machines with no HF access at all.
3. **Windows is a hostile runtime for this stack.** Four native-level failures had to be diagnosed,
   none of which appear in any tutorial: psycopg's async pool crashes on the default
   ProactorEventLoop; the uvicorn CLI re-forces that broken loop (so the app ships its own
   launcher); importing torch after pydantic causes a hard access violation (0xC0000005); and the
   sentence-transformers `CrossEncoder` wrapper segfaults outright — the reranker is reimplemented
   on raw `transformers` because of it. All eight runtime bugs are documented with fixes in
   [TECHNICAL.md](TECHNICAL.md) §11.
4. **The local services are genuinely unreliable.** Docker Desktop and Ollama die with machine
   sleep; long eval runs kept getting killed. The response was systematic hardening: retry wrappers
   on every Ollama call, connect/pool-open retries on Postgres, and incremental batched ingest
   (commit per 128 chunks) so a crash never loses completed embedding work. This paid off
   concretely: during the final evaluation run, **the Postgres container crashed mid-eval and the
   run survived it** — the pool-open retry bridged the container restart.
5. **No cloud judge.** The plan was a Gemini-judged RAGAS evaluation; the RAGAS release available
   at build time couldn't even import against the resolved dependency tree, and the network
   constraint made a cloud judge unattractive anyway. So the four standard generation metrics
   (faithfulness, answer relevancy, context precision, context recall) are computed by a
   transparent local rubric judge. The honest cost — self-judge bias — is stated in the report's
   limitations rather than hidden.

## How it works (one paragraph)

PDFs are loaded (PyMuPDF), stripped of cross-document boilerplate (24,286 repeated header/footer
lines removed from 5 books), split by a token-aware recursive chunker (~900 tokens, 15% overlap,
own code), embedded with bge-m3 (1024-d) and stored in Postgres+pgvector under an HNSW cosine
index — 1,721 chunks. A query runs dense top-50 and BM25 top-50, fuses them with Reciprocal Rank
Fusion (k=60), reranks the pool with a bge-reranker-v2-m3 cross-encoder down to 5 chunks, and
prompts qwen2.5:7b to answer **only** from those chunks with inline `[#chunk-id]` citations — or
to emit an exact refusal string when the context doesn't contain the answer. A FastAPI backend
(async psycopg3, raw SQL, no ORM, no LangChain) serves a small React/TS UI that shows the answer,
citations, and retrieved chunks with scores.

## What the numbers say

48-query gold set (43 answerable: 36 factoid / 5 paraphrase / 2 multi-hop; 5 unanswerable), every
gold chunk id validated against the ingested corpus. Full tables in [EVAL_REPORT.md](EVAL_REPORT.md).

**Retrieval (n=43):**

| config | R@1 | R@5 | MRR | NDCG@10 |
|---|---|---|---|---|
| dense | **0.616** | 0.884 | **0.753** | **0.799** |
| hybrid (BM25+RRF) | 0.407 | 0.860 | 0.620 | 0.687 |
| hybrid + rerank | 0.570 | **0.942** | 0.729 | 0.783 |

**Generation (n=43, local judge):** hybrid+rerank beats dense on *all four* metrics — faithfulness
0.670 vs 0.665, relevancy 0.926 vs 0.874, context precision 0.754 vs 0.686, context recall 0.716
vs 0.556 — and refuses 4/5 out-of-corpus questions vs dense's 2/5.

Three findings worth a reviewer's attention:

- **Different stages win different metrics.** Dense owns top-1; the reranker owns recall@k. The
  shipped config is hybrid+rerank because a generator reading 5 chunks cares about recall@5, not
  R@1. Knowing *which* metric your downstream consumer cares about is the difference between a
  benchmark and a decision.
- **The retrieval advantage propagates.** The reranker's +0.06 recall@5 becomes +0.16 context
  recall and +0.05 answer relevancy at the generation stage, and doubles refusal accuracy. The
  pipeline's thesis — better context in, better answers out — is measured at both stages, not
  assumed.
- **Small eval sets lie.** The 25→48 query growth flipped a headline conclusion (see above). Also
  instructive: on an earlier tiny corpus (40 chunks) where recall saturated, the *LLM* reranker
  outscored the cross-encoder — the "wrong" result, caused by scale, which corrected itself on the
  real corpus.

## What went wrong (kept on purpose)

The evaluation log is append-only and the report has a limitations section because the failures are
part of the result:

- A **config drift** (`OLLAMA_LLM_MODEL` silently set to `gemma3:4b` during an experiment) was
  caught *mid-eval-run*; seventeen minutes of judge scores had to be discarded because they were
  about to be published as qwen numbers. The eval log header records the judge model per run — which
  is how the drift was confirmed — and the operating notes now mandate a `.env` check before evals.
- **Postgres died during the final eval** (the known Docker-drop failure) — the retry hardening
  from an earlier hardening pass absorbed it: the run bridged the container restart and finished.
- **Refusal is the weakest link**: even the best config answers 1 of 5 unanswerable questions. The
  next feature is a retrieval-score gate, and the report says so instead of rounding 4/5 up to
  "works."

## What I'd add next

In priority order: a relevance-threshold refusal gate (measured weakness); structure-aware chunking
(split on headings, prefix section titles); HyDE / query expansion for the paraphrase and multi-hop
types (weakest per-type numbers); content-hash chunk ids so re-ingest stops invalidating the gold
set; ~100-query gold set for per-type confidence; an independent (non-self) judge for unbiased
absolute generation numbers.

## Honesty notes

- The generation judge is the generator's own model — *relative* config comparisons are meaningful
  (same judge both sides), absolute scores should not be quoted as ground truth.
- Per-type retrieval numbers on 5 paraphrase / 2 multi-hop queries are directional, not stable.
- All numbers come from `eval/run_eval.py` runs appended to [EVAL_LOG.md](EVAL_LOG.md); nothing in
  the report is hand-computed or extrapolated.

---

*Stack: Python 3.12 · FastAPI + psycopg3 (async, raw SQL) · PostgreSQL + pgvector (HNSW) ·
bm25s · bge-m3 · bge-reranker-v2-m3 · qwen2.5:7b via Ollama · React + TypeScript (Vite) ·
pytest / ruff / mypy. Setup and reproduction: [../README.md](../README.md).*
