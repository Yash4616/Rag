from __future__ import annotations

import pytest

from app.retrievers.hybrid_rrf import rrf_fuse


def test_rrf_overlap_ranks_shared_first() -> None:
    # id 2 is high in both lists -> should win; id 3 second.
    fused = rrf_fuse([[1, 2, 3], [2, 3, 4]], k=60)
    ids = [cid for cid, _ in fused]
    assert ids == [2, 3, 1, 4]


def test_rrf_scores_match_formula() -> None:
    fused = dict(rrf_fuse([[1, 2, 3], [2, 3, 4]], k=60))
    assert fused[2] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1] == pytest.approx(1 / 61)
    assert fused[4] == pytest.approx(1 / 63)


def test_rrf_tie_break_by_ascending_id() -> None:
    fused = rrf_fuse([[1], [2]], k=60)  # equal scores
    assert [cid for cid, _ in fused] == [1, 2]


def test_rrf_top_n() -> None:
    fused = rrf_fuse([[1, 2, 3, 4, 5]], k=60, top_n=2)
    assert len(fused) == 2
    assert [cid for cid, _ in fused] == [1, 2]


def test_rrf_single_list_preserves_order() -> None:
    fused = rrf_fuse([[9, 8, 7]], k=60)
    assert [cid for cid, _ in fused] == [9, 8, 7]
