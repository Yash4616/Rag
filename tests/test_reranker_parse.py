from __future__ import annotations

from app.rerank.ollama_reranker import parse_score


def test_plain_integer() -> None:
    assert parse_score("8") == 8.0


def test_embedded_in_text() -> None:
    assert parse_score("Score: 7/10") == 7.0  # first number wins


def test_decimal() -> None:
    assert parse_score("9.5") == 9.5


def test_clamp_above_ten() -> None:
    assert parse_score("99") == 10.0


def test_clamp_below_zero() -> None:
    assert parse_score("-3") == 0.0


def test_empty_and_none() -> None:
    assert parse_score("") == 0.0
    assert parse_score(None) == 0.0


def test_no_number() -> None:
    assert parse_score("not relevant") == 0.0
