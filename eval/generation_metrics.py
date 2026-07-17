"""Generation-quality metrics via a local LLM judge (Ollama) — fully offline.

RAGAS 0.4.3 is incompatible with the resolved langchain-core 1.x in this environment
(import error on `langchain_community.chat_models.vertexai`), and the only available judge
here is local. So the four standard metrics are scored directly by the local judge, mirroring
RAGAS definitions (each a rubric 0-10 normalized to 0..1):

  - faithfulness:      fraction of the answer's claims supported by the retrieved context
  - answer_relevancy:  how directly the answer addresses the question
  - context_precision: how much of the retrieved context is relevant to the question
  - context_recall:    whether the context covers the reference answer

Swap in a stronger judge (Gemini / RAGAS proper) by replacing LocalJudge when on a network
with a key.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import fmean

from app.config import settings

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def parse_0_10(text: str | None) -> float:
    """Extract a 0-10 rating from the judge reply, clamp, normalize to 0..1."""
    match = _NUM_RE.search(text or "")
    if not match:
        return 0.0
    try:
        value = float(match.group())
    except ValueError:
        return 0.0
    return max(0.0, min(10.0, value)) / 10.0


def join_contexts(contexts: list[str], max_chars_each: int = 800) -> str:
    return "\n---\n".join(" ".join(c.split())[:max_chars_each] for c in contexts)


@dataclass
class GenerationScores:
    n: int
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float

    def as_row(self) -> dict[str, float | int]:
        return {
            "n": self.n,
            "faithfulness": round(self.faithfulness, 4),
            "answer_relevancy": round(self.answer_relevancy, 4),
            "context_precision": round(self.context_precision, 4),
            "context_recall": round(self.context_recall, 4),
        }


def aggregate_generation(samples: list[tuple[float, float, float, float]]) -> GenerationScores:
    """samples: list of (faithfulness, answer_relevancy, context_precision, context_recall)."""
    if not samples:
        return GenerationScores(0, 0.0, 0.0, 0.0, 0.0)
    cols = list(zip(*samples, strict=True))
    return GenerationScores(
        n=len(samples),
        faithfulness=fmean(cols[0]),
        answer_relevancy=fmean(cols[1]),
        context_precision=fmean(cols[2]),
        context_recall=fmean(cols[3]),
    )


_FAITHFULNESS_SYS = (
    "You grade FAITHFULNESS. Given CONTEXT and ANSWER, output a single number 0-10: "
    "10 = every factual claim in the answer is directly supported by the context, "
    "0 = none are supported. Output the number only."
)
_RELEVANCY_SYS = (
    "You grade ANSWER RELEVANCY. Output a single number 0-10: 10 = the answer directly and "
    "completely addresses the question, 0 = unrelated. Output the number only."
)
_PRECISION_SYS = (
    "You grade CONTEXT PRECISION. Output a single number 0-10: 10 = all provided context "
    "passages are relevant to answering the question, 0 = all irrelevant. Number only."
)
_RECALL_SYS = (
    "You grade CONTEXT RECALL. Output a single number 0-10: 10 = the context contains all "
    "information needed to produce the reference answer, 0 = none of it. Number only."
)


class LocalJudge:
    def __init__(self, model: str | None = None, host: str | None = None) -> None:
        import ollama

        self._client = ollama.Client(host=host or settings.ollama_host)
        self.model = model or settings.ollama_llm_model

    def _rate(self, system: str, user: str) -> float:
        from app.ollama_client import with_retry

        resp = with_retry(
            lambda: self._client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                options={"temperature": 0.0, "num_predict": 6},
            )
        )
        return parse_0_10(resp["message"]["content"])

    def faithfulness(self, answer: str, contexts: list[str]) -> float:
        ctx = join_contexts(contexts)
        return self._rate(
            _FAITHFULNESS_SYS, f"CONTEXT:\n{ctx}\n\nANSWER:\n{answer}\n\nScore (0-10):"
        )

    def answer_relevancy(self, question: str, answer: str) -> float:
        return self._rate(
            _RELEVANCY_SYS, f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\nScore (0-10):"
        )

    def context_precision(self, question: str, contexts: list[str]) -> float:
        ctx = join_contexts(contexts)
        return self._rate(
            _PRECISION_SYS, f"QUESTION:\n{question}\n\nCONTEXT:\n{ctx}\n\nScore (0-10):"
        )

    def context_recall(self, reference: str, contexts: list[str]) -> float:
        ctx = join_contexts(contexts)
        return self._rate(
            _RECALL_SYS, f"REFERENCE ANSWER:\n{reference}\n\nCONTEXT:\n{ctx}\n\nScore (0-10):"
        )

    def score_sample(
        self, question: str, answer: str, contexts: list[str], reference: str
    ) -> tuple[float, float, float, float]:
        return (
            self.faithfulness(answer, contexts),
            self.answer_relevancy(question, answer),
            self.context_precision(question, contexts),
            self.context_recall(reference, contexts),
        )
