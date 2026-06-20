"""Grounded + cited generation prompt with an explicit refusal contract."""
from __future__ import annotations

from app.retrievers.base import Candidate

REFUSAL_TEXT = "I don't have enough information to answer this based on the provided sources."

SYSTEM_PROMPT = f"""You are a precise research assistant. Answer the question using ONLY the \
numbered context passages provided.

Rules:
- Ground every claim in the context. After each claim, cite the supporting passage id(s) \
inline, e.g. [#3] or [#3][#7].
- Do NOT use outside knowledge or guess. Use only what the passages state.
- If the passages do not contain enough information to answer, reply EXACTLY with:
  "{REFUSAL_TEXT}"
- Be concise and factual."""


def build_context_block(candidates: list[Candidate]) -> str:
    blocks = []
    for c in candidates:
        blocks.append(f"[#{c.chunk_id}] (source: {c.doc_id})\n{c.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, candidates: list[Candidate]) -> list[dict[str, str]]:
    context = build_context_block(candidates)
    user = (
        f"Context passages:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the passages above, with inline [#id] citations."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
