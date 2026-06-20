"""Reciprocal Rank Fusion over multiple ranked id lists (app-side, no DB)."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence


def rrf_fuse(
    rank_lists: Sequence[Sequence[int]], k: int = 60, top_n: int | None = None
) -> list[tuple[int, float]]:
    """Fuse ranked chunk-id lists. score(id) = sum 1/(k + rank), rank 1-based.

    Deterministic: ties broken by ascending chunk_id.
    """
    scores: dict[int, float] = defaultdict(float)
    for rank_list in rank_lists:
        for rank, cid in enumerate(rank_list, start=1):
            scores[cid] += 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return fused[:top_n] if top_n is not None else fused
