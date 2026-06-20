# Evaluation Report — Local RAG

A retrieval-augmented generation system built **evaluation-first**: every retrieval and
generation change is measured on a fixed labeled set before it's kept. Runs **100% locally**
(no cloud dependency) on a 6 GB GPU.

## 1. System at a glance
```
PDFs/markdown → token-aware chunking (900 tok / 15% overlap)
  → bge-m3 embeddings (1024-d, via Ollama) → Postgres + pgvector (HNSW cosine)
  → retrieval: dense → +BM25 +RRF(k=60) → +rerank (top-50→5)
  → generation: qwen2.5:7b, grounded answers with inline [#id] citations + refusal
  → FastAPI + React/TS demo UI
```
Full architecture: [ARCHITECTURE.md](ARCHITECTURE.md). Raw run log: [EVAL_LOG.md](EVAL_LOG.md).

## 2. Stack & key decisions
| Concern | Choice | Why |
|---|---|---|
| Embeddings | `bge-m3` (1024-d) via Ollama | strong multilingual dense; local |
| Vector store | Postgres + pgvector 0.8, HNSW cosine | no extra DB; SQL is transparent |
| Lexical | `bm25s` (persisted per embed_model) | fast, pure-local |
| Fusion | Reciprocal Rank Fusion, k=60 | simple, robust rank combiner |
| Reranker | **LLM reranker on qwen2.5:7b** | the HF cross-encoder CDN is firewall-blocked on this network; the LLM reranker keeps rerank fully local (cross-encoder path preserved in code) |
| Generator | `qwen2.5:7b` via Ollama | fits 6 GB; good citation discipline |
| Retrieval metrics | recall@k, MRR, NDCG (pure Python) | deterministic, no LLM |
| Generation metrics | local LLM judge (faithfulness, answer relevancy, context precision/recall) | RAGAS 0.4.3 was import-incompatible with langchain-core 1.x here; metrics computed directly against the local judge |

**The defining constraint:** the deployment network blocks HuggingFace's file CDN
(`us.aws.cdn.hf.co`, AWS CloudFront) at the TCP layer. The project was therefore made fully
local on Ollama — which doubles as the "everything local" story.

## 3. Results

### Retrieval (gold set: 24 answerable queries; bge-m3)
| config | recall@1 | recall@3 | MRR | NDCG@10 |
|---|---|---|---|---|
| dense (baseline) | 0.708 | 0.896 | 0.847 | 0.879 |
| hybrid (BM25+RRF) | 0.375 | 0.896 | 0.656 | 0.729 |
| **hybrid + rerank** | **0.771** | **0.958** | **0.879** | **0.909** |

### Generation (gold set: 24 answerable + 3 unanswerable; local qwen2.5:7b judge)
| config | faithfulness | answer_relevancy | context_precision | context_recall | refusal |
|---|---|---|---|---|---|
| dense | 0.629 | 0.879 | 0.671 | 0.608 | **3/3** |
| hybrid + rerank | _not measured_ | | | | — |

> The `hybrid+rerank` generation row is the one unmeasured cell — the dev box's Docker/Ollama were
> stopped before the (LLM-heavy, ~600-call) run finished. Reproduce with:
> `python -m eval.run_eval --generation --config hybrid_rerank` once Docker + Ollama are up.

recall@5 and recall@10 are saturated at 1.0 on this small corpus, so R@1 / MRR / NDCG are the
discriminating retrieval metrics.

## 4. What worked / findings
- **Eval caught a regression.** Adding BM25+RRF *hurt* overall (R@1 0.71→0.38, MRR 0.85→0.66):
  the corpus (C++ campus-prep handouts) repeats a boilerplate header on every page, so BM25 rewards
  lexical overlap on boilerplate and pushes the right chunk down — factoid recall@1 collapsed
  0.78→0.28 (it did help paraphrase, 0.50→0.75). Had we "assumed hybrid is better," this ships as a
  regression. The harness prevented that.
- **The reranker more than rescued it — it beat the baseline.** Reranking the fused pool gave the
  best config overall (R@1 0.77, MRR 0.88, NDCG 0.91 vs dense 0.71 / 0.85 / 0.88): it cleaned up the
  hybrid noise *and* lifted paraphrase to a perfect 1.0 — the standard cross-encoder-style win, here
  from a local LLM doing pointwise relevance scoring.
- **Refusal works.** All 3 out-of-corpus questions were correctly declined; answers carry inline
  `[#id]` citations to the supporting chunks (verified end-to-end).
- **Answers are relevant** (answer_relevancy ≈ 0.88); faithfulness/precision/recall sit mid-0.6,
  consistent with a strict 7B self-judge plus some boilerplate noise in the retrieved top-5.

## 5. Honest limitations
- **Tiny corpus / gold set.** 8 documents → 40 chunks; 24 answerable + 3 unanswerable queries.
  recall@5/@10 saturate and per-type n is small, so per-type numbers are noisy. Treat these as a
  working proof of the pipeline, not domain-general results. Expanding the corpus is one drop into
  `data/raw/` + re-ingest.
- **Domain mismatch.** The current corpus is C++ handouts, not the intended ML/robotics papers;
  swap the corpus before drawing portfolio conclusions.
- **Self-judge bias.** The generation judge is the *same* local model family that generates the
  answers; this inflates relevancy and adds noise. A stronger, independent judge (Gemini / RAGAS
  proper) is wired-but-disabled, pending a network that can reach it.
- **LLM reranker ≠ cross-encoder.** It's a pointwise relevance proxy, slower than a true
  cross-encoder, and only scores the top `rerank_pool` candidates.
- **Latency.** On 6 GB VRAM the reranker + judge are sequential LLM calls, so a full generation-eval
  run is minutes, not seconds. Fine for a demo; not tuned for throughput.

## 6. Reproduce
```bash
docker compose up -d            # Postgres + pgvector
ollama pull qwen2.5:7b bge-m3   # generator + embedder (Ollama registry)
cp .env.example .env
python -m app.ingest.pipeline   # data/raw → chunks → pgvector + BM25
python -m eval.run_eval --retrieval  --config hybrid_rerank
python -m eval.run_eval --generation --config hybrid_rerank
```
Demo UI: `python -m app.api.main` (API) + `cd frontend && npm install && npm run dev` (UI).
