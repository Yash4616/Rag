"""Chunker tests use a whitespace token counter so they run without transformers/torch."""
from __future__ import annotations

from app.ingest.chunker import Chunker


def word_counter(text: str) -> int:
    return len(text.split())


def test_short_text_single_chunk() -> None:
    chunker = Chunker(max_tokens=100, overlap=10, token_counter=word_counter)
    chunks = chunker.split("hello world this is short")
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].token_count == 5


def test_respects_max_tokens() -> None:
    text = ". ".join(f"sentence number {i} here" for i in range(200))
    chunker = Chunker(max_tokens=50, overlap=10, token_counter=word_counter)
    chunks = chunker.split(text)
    assert len(chunks) > 1
    for ch in chunks:
        # allow small slack: overlap tail + one piece can nudge slightly over budget
        assert ch.token_count <= 50 + 10


def test_indices_are_sequential() -> None:
    text = "\n\n".join(f"paragraph {i} with several words in it" for i in range(60))
    chunker = Chunker(max_tokens=40, overlap=8, token_counter=word_counter)
    chunks = chunker.split(text)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_overlap_carried_between_chunks() -> None:
    text = " ".join(f"w{i}" for i in range(300))
    chunker = Chunker(max_tokens=50, overlap=15, token_counter=word_counter)
    chunks = chunker.split(text)
    assert len(chunks) >= 2
    # The tail words of chunk i should reappear at the head of chunk i+1.
    first_tail = set(chunks[0].text.split()[-10:])
    second_head = set(chunks[1].text.split()[:20])
    assert first_tail & second_head


def test_overlap_must_be_smaller_than_max() -> None:
    import pytest

    with pytest.raises(ValueError):
        Chunker(max_tokens=20, overlap=20, token_counter=word_counter)


def test_hard_split_of_separatorless_text() -> None:
    text = "x" * 1000  # no separators
    chunker = Chunker(max_tokens=10, overlap=0, token_counter=lambda t: len(t))
    chunks = chunker.split(text)
    assert len(chunks) > 1
    assert "".join(c.text for c in chunks).replace(" ", "") == text
