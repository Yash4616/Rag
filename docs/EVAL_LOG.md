# EVAL_LOG

Append-only record of measured numbers per phase/config. Every later phase must beat the
baseline. Each entry is written by `eval.run_eval`.

---

## Phase 1 — Naive dense end-to-end
No metrics (by design). Establishes the pipeline:
`load (PDF+md) -> token-aware chunk (900 tok / 15% overlap) -> bge-m3 (1024d, Ollama) ->
pgvector HNSW cosine -> dense top-k -> qwen2.5:7b grounded+cited generation`.

## How to reproduce
```bash
python -m eval.run_eval --retrieval  --config dense          # then hybrid, hybrid_rerank
python -m eval.run_eval --generation --config hybrid_rerank  # local LLM judge + refusal count
```

## Setup for the numbers below
Corpus: 8 C++ campus-prep handouts → **40 chunks**. Gold set: **27 queries** (24 answerable:
18 factoid, 4 paraphrase, 2 multi-hop; 3 unanswerable). Embeddings: `bge-m3` via Ollama.
Reranker: LLM (`qwen2.5:7b`) — the HF cross-encoder CDN is firewall-blocked on this network,
so rerank is local. Generation judge: `qwen2.5:7b` (local).

<!-- measured entries appended below by run_eval -->

### Retrieval — `dense` — 2026-06-19 15:44
goldset: `eval/datasets/goldset.jsonl` · embed_model: `bge-m3` · answerable queries: 24

| config / type | n | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 |
|---|---|---|---|---|---|---|---|
| ALL | 24 | 0.7083 | 0.8958 | 1.0000 | 1.0000 | 0.8472 | 0.8794 |
| factoid | 18 | 0.7778 | 0.9444 | 1.0000 | 1.0000 | 0.8657 | 0.8996 |
| multi_hop | 2 | 0.5000 | 0.7500 | 1.0000 | 1.0000 | 1.0000 | 0.9252 |
| paraphrase | 4 | 0.5000 | 0.7500 | 1.0000 | 1.0000 | 0.6875 | 0.7654 |

### Retrieval — `hybrid` — 2026-06-19 15:44
goldset: `eval/datasets/goldset.jsonl` · embed_model: `bge-m3` · answerable queries: 24

| config / type | n | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 |
|---|---|---|---|---|---|---|---|
| ALL | 24 | 0.3750 | 0.8958 | 0.9583 | 0.9583 | 0.6562 | 0.7286 |
| factoid | 18 | 0.2778 | 0.8889 | 0.9444 | 0.9444 | 0.5694 | 0.6655 |
| multi_hop | 2 | 0.5000 | 0.7500 | 1.0000 | 1.0000 | 1.0000 | 0.9386 |
| paraphrase | 4 | 0.7500 | 1.0000 | 1.0000 | 1.0000 | 0.8750 | 0.9077 |

### Retrieval — `hybrid_rerank` — 2026-06-19 22:05
goldset: `eval/datasets/goldset.jsonl` · embed_model: `bge-m3` · answerable queries: 24

| config / type | n | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 |
|---|---|---|---|---|---|---|---|
| ALL | 24 | 0.7708 | 0.9583 | 1.0000 | 1.0000 | 0.8785 | 0.9086 |
| factoid | 18 | 0.7778 | 0.9444 | 1.0000 | 1.0000 | 0.8657 | 0.8996 |
| multi_hop | 2 | 0.2500 | 1.0000 | 1.0000 | 1.0000 | 0.7500 | 0.8066 |
| paraphrase | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### Generation — `dense` — 2026-06-19 15:08
goldset: `eval/datasets/goldset.jsonl` · judge: `qwen2.5:7b` (local)

| metric | value |
|---|---|
| faithfulness | 0.6292 |
| answer_relevancy | 0.8792 |
| context_precision | 0.6708 |
| context_recall | 0.6083 |
| answerable n | 24 |

refusal: 3/3 unanswerable correctly refused

### Comparison + interpretation
| config (24q, ALL) | recall@1 | MRR | NDCG@10 |
|---|---|---|---|
| dense (baseline) | 0.708 | 0.847 | 0.879 |
| hybrid (BM25+RRF) | 0.375 | 0.656 | 0.729 |
| **hybrid + rerank** | **0.771** | **0.879** | **0.909** |

Dense is a strong baseline; **hybrid regresses it** (repeated handout boilerplate feeds BM25 noise →
factoid R@1 0.78→0.28); the **LLM reranker beats the baseline** (R@1 0.771, MRR 0.879), restoring
factoid order and lifting paraphrase to 1.0. Generation: answer_relevancy 0.88, faithfulness 0.63,
**refusal 3/3**. `hybrid_rerank` generation is the one unmeasured cell (run
`--generation --config hybrid_rerank` with services up). Full write-up: docs/EVAL_REPORT.md.
