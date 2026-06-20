from __future__ import annotations

import re

from app.generate.prompt import REFUSAL_TEXT, build_messages
from app.retrievers.base import Candidate

_CITATION_RE = re.compile(r"\[#(\d+)\]")


def _cand(chunk_id: int, text: str) -> Candidate:
    return Candidate(
        chunk_id=chunk_id,
        score=0.9,
        text=text,
        doc_id="paper.pdf",
        source_path="data/raw/paper.pdf",
        chunk_index=chunk_id,
        rank=chunk_id,
    )


def test_messages_include_grounding_and_refusal_contract() -> None:
    msgs = build_messages("What is X?", [_cand(3, "X is a thing.")])
    system, user = msgs[0]["content"], msgs[1]["content"]
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    assert REFUSAL_TEXT in system
    assert "[#id]" in user or "inline" in user.lower()


def test_context_block_uses_chunk_ids() -> None:
    msgs = build_messages("Q?", [_cand(7, "alpha"), _cand(12, "beta")])
    user = msgs[1]["content"]
    assert "[#7]" in user and "[#12]" in user
    assert "alpha" in user and "beta" in user


def test_citation_regex_parses_ids() -> None:
    answer = "The robot uses LiDAR [#7] and a depth camera [#12][#7]."
    ids = sorted({int(m) for m in _CITATION_RE.findall(answer)})
    assert ids == [7, 12]
