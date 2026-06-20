"""Token-aware recursive character chunker (own code, no LangChain).

Strategy: recursively split text on a separator hierarchy until pieces fit under the
token budget, then greedily merge adjacent pieces into chunks of ~max_tokens with a
trailing token overlap carried into the next chunk. Token counting is injected so the
chunker is unit-testable without loading a model (default = bge-m3 tokenizer).
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

TokenCounter = Callable[[str], int]

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
_APPROX_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


@dataclass
class Chunk:
    chunk_index: int
    text: str
    token_count: int


def make_bge_m3_token_counter(model_name: str = "BAAI/bge-m3") -> TokenCounter:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    return count


def make_approx_token_counter() -> TokenCounter:
    """Dependency-free subword-ish proxy (words + punctuation as separate tokens).

    Used when the bge-m3 tokenizer can't be fetched from HuggingFace (offline / CDN
    blocked). Slightly overcounts vs the real tokenizer, which keeps chunks safely
    under the budget — fine for chunk sizing.
    """

    def count(text: str) -> int:
        return len(_APPROX_TOKEN_RE.findall(text))

    return count


class Chunker:
    def __init__(
        self,
        max_tokens: int,
        overlap: int,
        token_counter: TokenCounter,
        separators: list[str] | None = None,
    ) -> None:
        if overlap >= max_tokens:
            raise ValueError("overlap must be smaller than max_tokens")
        self.max_tokens = max_tokens
        self.overlap = overlap
        self.count = token_counter
        self.separators = separators or DEFAULT_SEPARATORS

    # --- recursive split into atoms that each fit the budget ---
    def _split(self, text: str, separators: list[str]) -> list[str]:
        if not text:
            return []
        if self.count(text) <= self.max_tokens:
            return [text]
        if not separators:
            return self._hard_split(text)

        sep, rest = separators[0], separators[1:]
        if sep == "":
            return self._hard_split(text)

        parts = text.split(sep)
        pieces: list[str] = []
        for i, part in enumerate(parts):
            seg = part + (sep if i < len(parts) - 1 else "")
            if not seg:
                continue
            if self.count(seg) <= self.max_tokens:
                pieces.append(seg)
            else:
                pieces.extend(self._split(seg, rest))
        return pieces

    def _hard_split(self, text: str) -> list[str]:
        """Last-resort split for an atom with no usable separators (e.g. a huge token run)."""
        tokens = max(self.count(text), 1)
        approx_chars = max(int(len(text) * self.max_tokens / tokens), 1)
        return [text[i : i + approx_chars] for i in range(0, len(text), approx_chars)]

    # --- greedy merge with token overlap ---
    def _overlap_tail(self, pieces: list[str]) -> tuple[list[str], int]:
        tail: list[str] = []
        total = 0
        for piece in reversed(pieces):
            pt = self.count(piece)
            if total + pt > self.overlap and tail:
                break
            tail.insert(0, piece)
            total += pt
        return tail, total

    def split(self, text: str) -> list[Chunk]:
        pieces = self._split(text, self.separators)
        chunk_texts: list[str] = []
        current: list[str] = []
        cur_tokens = 0

        for piece in pieces:
            pt = self.count(piece)
            if current and cur_tokens + pt > self.max_tokens:
                chunk_texts.append("".join(current))
                if self.overlap > 0:
                    current, cur_tokens = self._overlap_tail(current)
                else:
                    current, cur_tokens = [], 0
            current.append(piece)
            cur_tokens += pt

        if current:
            chunk_texts.append("".join(current))

        out: list[Chunk] = []
        for idx, raw in enumerate(chunk_texts):
            body = raw.strip()
            if not body:
                continue
            out.append(Chunk(chunk_index=idx, text=body, token_count=self.count(body)))
        # Re-number after dropping any empty chunks.
        for new_idx, ch in enumerate(out):
            ch.chunk_index = new_idx
        return out
