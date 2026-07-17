# EVAL_LOG

Append-only record of measured numbers per config, written by `eval.run_eval`.

---

## Corpus & setup (current)
**Corpus:** 5 ML books/papers (Machine-Learning-Systems Vol1, Understanding ML Theory & Algorithms,
MLBOOK, + 2 small) → **1,721 chunks** after boilerplate stripping (**24,286** repeated header/footer
lines removed). **Gold set:** **48 queries** (43 answerable: 36 factoid, 5 paraphrase, 2 multi-hop;
5 unanswerable). **Embeddings:** bge-m3 via Ollama. **Reranker:** cross-encoder `bge-reranker-v2-m3`
(GPU) by default. **Judge:** qwen2.5:7b (local).

> This log is **append-only**; entries are kept in run order as a faithful history.
> Entries dated **2026-06-20 with n=22** are the earlier 25-query gold set — superseded by the
> 48-query (n=43) runs below them, which are the current headline numbers. Runs on the even older
> C++ handout corpus live in git history only.

## How to reproduce
```bash
python -m eval.run_eval --retrieval  --config dense        # then hybrid, hybrid_rerank
python -m eval.run_eval --generation --config hybrid_rerank
```

<!-- measured entries appended below by run_eval -->

### Retrieval — `dense` — 2026-06-20 21:54
goldset: `eval/datasets/goldset.jsonl` · embed_model: `bge-m3` · answerable queries: 22

| config / type | n | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 |
|---|---|---|---|---|---|---|---|
| ALL | 22 | 0.6364 | 0.8182 | 0.8182 | 0.9091 | 0.7338 | 0.7793 |
| factoid | 18 | 0.7222 | 0.8889 | 0.8889 | 1.0000 | 0.8135 | 0.8584 |
| multi_hop | 1 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.5000 | 0.6934 |
| paraphrase | 3 | 0.3333 | 0.3333 | 0.3333 | 0.3333 | 0.3333 | 0.3333 |

### Retrieval — `hybrid` — 2026-06-20 21:54
goldset: `eval/datasets/goldset.jsonl` · embed_model: `bge-m3` · answerable queries: 22

| config / type | n | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 |
|---|---|---|---|---|---|---|---|
| ALL | 22 | 0.5000 | 0.8409 | 0.9318 | 0.9545 | 0.6871 | 0.7529 |
| factoid | 18 | 0.5556 | 0.8889 | 0.9444 | 0.9444 | 0.7148 | 0.7728 |
| multi_hop | 1 | 0.0000 | 0.5000 | 0.5000 | 1.0000 | 0.5000 | 0.5912 |
| paraphrase | 3 | 0.3333 | 0.6667 | 1.0000 | 1.0000 | 0.5833 | 0.6872 |

### Retrieval — `hybrid_rerank` — 2026-06-20 21:56
goldset: `eval/datasets/goldset.jsonl` · embed_model: `bge-m3` · answerable queries: 22

| config / type | n | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 |
|---|---|---|---|---|---|---|---|
| ALL | 22 | 0.6591 | 0.9091 | 0.9545 | 0.9545 | 0.7992 | 0.8352 |
| factoid | 18 | 0.6667 | 0.8889 | 0.9444 | 0.9444 | 0.7917 | 0.8308 |
| multi_hop | 1 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9197 |
| paraphrase | 3 | 0.6667 | 1.0000 | 1.0000 | 1.0000 | 0.7778 | 0.8333 |

### Generation — `dense` — 2026-06-20 22:23
goldset: `eval/datasets/goldset.jsonl` · judge: `qwen2.5:7b` (local)

| metric | value |
|---|---|
| faithfulness | 0.6364 |
| answer_relevancy | 0.8864 |
| context_precision | 0.6818 |
| context_recall | 0.5136 |
| answerable n | 22 |

refusal: 2/3 unanswerable correctly refused

### Generation — `hybrid_rerank` — 2026-06-20 22:51
goldset: `eval/datasets/goldset.jsonl` · judge: `qwen2.5:7b` (local)

| metric | value |
|---|---|
| faithfulness | 0.6182 |
| answer_relevancy | 0.8636 |
| context_precision | 0.6682 |
| context_recall | 0.6955 |
| answerable n | 22 |

refusal: 3/3 unanswerable correctly refused

### Retrieval — `dense` — 2026-06-20 23:00
goldset: `eval/datasets/goldset.jsonl` · embed_model: `bge-m3` · answerable queries: 43

| config / type | n | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 |
|---|---|---|---|---|---|---|---|
| ALL | 43 | 0.6163 | 0.8605 | 0.8837 | 0.9302 | 0.7533 | 0.7991 |
| factoid | 36 | 0.6667 | 0.9167 | 0.9444 | 1.0000 | 0.8026 | 0.8519 |
| multi_hop | 2 | 0.2500 | 1.0000 | 1.0000 | 1.0000 | 0.7500 | 0.8467 |
| paraphrase | 5 | 0.4000 | 0.4000 | 0.4000 | 0.4000 | 0.4000 | 0.4000 |

### Retrieval — `hybrid` — 2026-06-20 23:00
goldset: `eval/datasets/goldset.jsonl` · embed_model: `bge-m3` · answerable queries: 43

| config / type | n | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 |
|---|---|---|---|---|---|---|---|
| ALL | 43 | 0.4070 | 0.7907 | 0.8605 | 0.9186 | 0.6198 | 0.6874 |
| factoid | 36 | 0.4167 | 0.8333 | 0.8889 | 0.9444 | 0.6223 | 0.7026 |
| multi_hop | 2 | 0.2500 | 0.5000 | 0.5000 | 0.7500 | 0.7500 | 0.6022 |
| paraphrase | 5 | 0.4000 | 0.6000 | 0.8000 | 0.8000 | 0.5500 | 0.6123 |

### Retrieval — `hybrid_rerank` — 2026-06-20 23:03
goldset: `eval/datasets/goldset.jsonl` · embed_model: `bge-m3` · answerable queries: 43

| config / type | n | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 |
|---|---|---|---|---|---|---|---|
| ALL | 43 | 0.5698 | 0.8953 | 0.9419 | 0.9535 | 0.7287 | 0.7831 |
| factoid | 36 | 0.5833 | 0.9167 | 0.9722 | 0.9722 | 0.7361 | 0.7957 |
| multi_hop | 2 | 0.2500 | 0.7500 | 0.7500 | 1.0000 | 0.7500 | 0.7625 |
| paraphrase | 5 | 0.6000 | 0.8000 | 0.8000 | 0.8000 | 0.6667 | 0.7000 |

### Generation — `hybrid_rerank` — 2026-07-17 21:33
goldset: `eval/datasets/goldset.jsonl` · judge: `qwen2.5:7b` (local)

| metric | value |
|---|---|
| faithfulness | 0.6698 |
| answer_relevancy | 0.9256 |
| context_precision | 0.7535 |
| context_recall | 0.7163 |
| answerable n | 43 |

refusal: 4/5 unanswerable correctly refused

### Generation — `dense` — 2026-07-17 22:05
goldset: `eval/datasets/goldset.jsonl` · judge: `qwen2.5:7b` (local)

| metric | value |
|---|---|
| faithfulness | 0.6651 |
| answer_relevancy | 0.8744 |
| context_precision | 0.686 |
| context_recall | 0.5558 |
| answerable n | 43 |

refusal: 2/5 unanswerable correctly refused
