"""Hand-checked fixtures for the retrieval metrics."""
from __future__ import annotations

import math

import pytest

from eval.retrieval_metrics import (
    aggregate,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

RETRIEVED = [10, 20, 30, 40, 50]


def test_recall_at_k_single_gold() -> None:
    gold = {30}  # at rank 3
    assert recall_at_k(RETRIEVED, gold, 1) == 0.0
    assert recall_at_k(RETRIEVED, gold, 3) == 1.0
    assert recall_at_k(RETRIEVED, gold, 5) == 1.0


def test_recall_at_k_partial() -> None:
    gold = {10, 30}  # ranks 1 and 3
    assert recall_at_k(RETRIEVED, gold, 1) == 0.5
    assert recall_at_k(RETRIEVED, gold, 3) == 1.0


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(RETRIEVED, {10}) == 1.0
    assert reciprocal_rank(RETRIEVED, {30}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RETRIEVED, {999}) == 0.0  # miss


def test_ndcg_single_gold_at_rank3() -> None:
    # gain at position 3 -> 1/log2(4)=0.5; ideal IDCG = 1/log2(2)=1 -> 0.5
    assert ndcg_at_k(RETRIEVED, {30}, 10) == pytest.approx(0.5)


def test_ndcg_two_gold() -> None:
    gold = {10, 30}  # positions 1 and 3
    dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)  # 1 + 0.5
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)  # ideal: ranks 1,2
    assert ndcg_at_k(RETRIEVED, gold, 3) == pytest.approx(dcg / idcg)


def test_empty_gold_is_zero() -> None:
    assert recall_at_k(RETRIEVED, set(), 5) == 0.0
    assert reciprocal_rank(RETRIEVED, set()) == 0.0
    assert ndcg_at_k(RETRIEVED, set(), 5) == 0.0


def test_aggregate_means() -> None:
    rankings = [
        ([10, 20, 30], {10}),  # perfect: R@1=1, RR=1, ndcg@10=1
        ([10, 20, 30], {30}),  # R@1=0, R@3=1, RR=1/3, ndcg@10=1/log2(4)=0.5
    ]
    scores = aggregate(rankings, ks=(1, 3), ndcg_ks=(10,))
    assert scores.n == 2
    assert scores.recall[1] == pytest.approx(0.5)
    assert scores.recall[3] == pytest.approx(1.0)
    assert scores.mrr == pytest.approx((1 + 1 / 3) / 2)
    assert scores.ndcg[10] == pytest.approx((1 + 0.5) / 2)


def test_aggregate_empty() -> None:
    scores = aggregate([], ks=(1, 5), ndcg_ks=(10,))
    assert scores.n == 0
    assert scores.mrr == 0.0
    assert scores.recall[1] == 0.0
