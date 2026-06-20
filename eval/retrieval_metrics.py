"""Pure-Python retrieval metrics vs gold chunk ids (no LLM). Binary relevance."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean


def recall_at_k(retrieved: Sequence[int], gold: set[int], k: int) -> float:
    if not gold:
        return 0.0
    topk = retrieved[:k]
    hits = sum(1 for cid in gold if cid in topk)
    return hits / len(gold)


def reciprocal_rank(retrieved: Sequence[int], gold: set[int]) -> float:
    for i, cid in enumerate(retrieved, start=1):
        if cid in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[int], gold: set[int], k: int) -> float:
    if not gold:
        return 0.0
    dcg = sum(
        1.0 / math.log2(i + 1)
        for i, cid in enumerate(retrieved[:k], start=1)
        if cid in gold
    )
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


@dataclass
class RetrievalScores:
    n: int
    recall: dict[int, float]
    mrr: float
    ndcg: dict[int, float]

    def as_row(self) -> dict[str, float | int]:
        row: dict[str, float | int] = {"n": self.n, "mrr": round(self.mrr, 4)}
        for k, v in self.recall.items():
            row[f"recall@{k}"] = round(v, 4)
        for k, v in self.ndcg.items():
            row[f"ndcg@{k}"] = round(v, 4)
        return row


def aggregate(
    rankings: list[tuple[Sequence[int], set[int]]],
    ks: tuple[int, ...] = (1, 3, 5, 10),
    ndcg_ks: tuple[int, ...] = (10,),
) -> RetrievalScores:
    """rankings: list of (retrieved_chunk_ids_ranked, gold_chunk_ids) per query."""
    n = len(rankings)
    if n == 0:
        return RetrievalScores(0, {k: 0.0 for k in ks}, 0.0, {k: 0.0 for k in ndcg_ks})
    recall = {k: fmean(recall_at_k(r, g, k) for r, g in rankings) for k in ks}
    mrr = fmean(reciprocal_rank(r, g) for r, g in rankings)
    ndcg = {k: fmean(ndcg_at_k(r, g, k) for r, g in rankings) for k in ndcg_ks}
    return RetrievalScores(n=n, recall=recall, mrr=mrr, ndcg=ndcg)
