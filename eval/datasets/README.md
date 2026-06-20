# Gold evaluation set

Author your real set as `goldset.jsonl` in this folder (see `goldset.example.jsonl` for the
format). 30–50 rows, one JSON object per line:

| field | meaning |
|---|---|
| `question` | the query |
| `reference_answer` | short ground-truth answer (used by RAGAS in Phase 4) |
| `gold_doc_id` | `doc_id` of the source (path relative to `data/raw`, forward-slashed) |
| `gold_chunk_ids` | the **real** `chunks.id` values that answer it (empty for unanswerable) |
| `query_type` | `factoid` \| `paraphrase` \| `multi_hop` \| `unanswerable` |

Deliberately mix types: `factoid` (favors BM25), `paraphrase` (favors dense), `multi_hop`,
and 3–5 `unanswerable` negatives (test refusal + faithfulness in Phase 4).

## Authoring workflow (after `make ingest`)
```bash
# Find candidate gold chunk ids for a question:
python -m eval.authoring search "your question here" --k 10

# Validate that every gold_chunk_id is real and matches its gold_doc_id:
python -m eval.authoring validate eval/datasets/goldset.jsonl

# Write a fresh template to start from:
python -m eval.authoring template eval/datasets/goldset.jsonl
```
`unanswerable` rows are excluded from retrieval metrics (no gold chunks) and drive the
refusal/faithfulness checks in Phase 4.
