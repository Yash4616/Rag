from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Candidate:
    chunk_id: int
    score: float
    text: str
    doc_id: str
    source_path: str
    chunk_index: int
    rank: int = 0
