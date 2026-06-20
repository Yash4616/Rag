"""Gold evaluation set: schema, loader, and shared constants.

One JSONL row per query:
  {
    "question": "...",
    "reference_answer": "...",
    "gold_doc_id": "paper.pdf",          # doc_id (path relative to data/raw)
    "gold_chunk_ids": [12, 13],          # real chunks.id values (empty for unanswerable)
    "query_type": "factoid"              # factoid | paraphrase | multi_hop | unanswerable
  }
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ALLOWED_QUERY_TYPES = {"factoid", "paraphrase", "multi_hop", "unanswerable"}


@dataclass
class GoldRecord:
    question: str
    reference_answer: str
    gold_doc_id: str
    gold_chunk_ids: list[int]
    query_type: str

    @property
    def is_answerable(self) -> bool:
        return self.query_type != "unanswerable" and bool(self.gold_chunk_ids)

    @property
    def gold_set(self) -> set[int]:
        return set(self.gold_chunk_ids)


def load_goldset(path: str) -> list[GoldRecord]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Gold set not found: {p.resolve()}")
    records: list[GoldRecord] = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            obj = json.loads(line)
            records.append(
                GoldRecord(
                    question=obj["question"],
                    reference_answer=obj.get("reference_answer", ""),
                    gold_doc_id=obj.get("gold_doc_id", ""),
                    gold_chunk_ids=[int(x) for x in obj.get("gold_chunk_ids", [])],
                    query_type=obj.get("query_type", "factoid"),
                )
            )
    return records
