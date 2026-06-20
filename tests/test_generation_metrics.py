from __future__ import annotations

import pytest

from eval.generation_metrics import aggregate_generation, join_contexts, parse_0_10


def test_parse_normalizes_to_unit() -> None:
    assert parse_0_10("8") == 0.8
    assert parse_0_10("10") == 1.0
    assert parse_0_10("0") == 0.0


def test_parse_clamps_and_handles_text() -> None:
    assert parse_0_10("Score: 7/10") == 0.7  # first number
    assert parse_0_10("99") == 1.0
    assert parse_0_10("-2") == 0.0
    assert parse_0_10("") == 0.0
    assert parse_0_10(None) == 0.0


def test_join_contexts_truncates_and_separates() -> None:
    joined = join_contexts(["a " * 1000, "short"], max_chars_each=10)
    assert "\n---\n" in joined
    parts = joined.split("\n---\n")
    assert len(parts[0]) <= 10
    assert parts[1] == "short"


def test_aggregate_means() -> None:
    samples = [(1.0, 0.8, 0.6, 0.4), (0.0, 0.2, 0.4, 0.6)]
    scores = aggregate_generation(samples)
    assert scores.n == 2
    assert scores.faithfulness == pytest.approx(0.5)
    assert scores.answer_relevancy == pytest.approx(0.5)
    assert scores.context_precision == pytest.approx(0.5)
    assert scores.context_recall == pytest.approx(0.5)


def test_aggregate_empty() -> None:
    scores = aggregate_generation([])
    assert scores.n == 0
    assert scores.faithfulness == 0.0
