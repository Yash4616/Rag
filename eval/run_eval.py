"""Eval entrypoint.

  python -m eval.run_eval --retrieval  [--config dense] [--goldset PATH] [--k-retrieve 10]
  python -m eval.run_eval --generation [--config hybrid_rerank]

Retrieval eval prints recall@k / MRR / NDCG (overall + per query_type). Generation eval scores
faithfulness / answer_relevancy / context_precision / context_recall with a local LLM judge
and reports the refusal count on unanswerable queries. Both append to docs/EVAL_LOG.md.
`--config` selects the retrieval stack: `dense`, `hybrid`, or `hybrid_rerank`.
"""
from __future__ import annotations

try:  # preload torch before pydantic native exts (Windows access-violation fix)
    import torch  # noqa: F401
except ModuleNotFoundError:
    pass

import argparse
import asyncio
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from app.config import settings
from app.db import close_pool, connection, open_pool
from app.embedders import get_embedder
from app.generate.ollama_llm import OllamaGenerator
from app.generate.prompt import REFUSAL_TEXT
from app.pipeline import RAGPipeline
from app.retrievers.service import build_retrieval_service, config_flags
from eval.generation_metrics import LocalJudge, aggregate_generation
from eval.goldset import GoldRecord, load_goldset
from eval.retrieval_metrics import RetrievalScores, aggregate

EVAL_LOG = "docs/EVAL_LOG.md"
RETRIEVAL_CONFIGS = ("dense", "hybrid", "hybrid_rerank")
_COLS = ("recall@1", "recall@3", "recall@5", "recall@10", "mrr", "ndcg@10")


def _scores_table(rows: list[tuple[str, RetrievalScores]]) -> str:
    header = "| config / type | n | " + " | ".join(_COLS) + " |"
    sep = "|" + "---|" * (len(_COLS) + 2)
    lines = [header, sep]
    for name, s in rows:
        row = s.as_row()
        cells = " | ".join(f"{row.get(c, 0.0):.4f}" for c in _COLS)
        lines.append(f"| {name} | {s.n} | {cells} |")
    return "\n".join(lines)


def _append_log(
    config: str, goldset_path: str, embed_model: str, overall: RetrievalScores, table: str
) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    block = (
        f"\n### Retrieval — `{config}` — {stamp}\n"
        f"goldset: `{goldset_path}` · embed_model: `{embed_model}` · "
        f"answerable queries: {overall.n}\n\n"
        f"{table}\n"
    )
    Path(EVAL_LOG).parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_LOG, "a", encoding="utf-8") as f:
        f.write(block)


async def run_retrieval(config: str, goldset_path: str, k_retrieve: int, log: bool) -> None:
    records: list[GoldRecord] = load_goldset(goldset_path)
    answerable = [r for r in records if r.is_answerable]
    skipped = len(records) - len(answerable)
    if not answerable:
        raise SystemExit("No answerable rows in the gold set — author some with eval.authoring.")

    embedder = get_embedder()
    use_hybrid, use_rerank = config_flags(config)
    service = build_retrieval_service(use_hybrid, use_rerank, embedder=embedder)
    per_type: dict[str, list[tuple[Sequence[int], set[int]]]] = defaultdict(list)
    overall_rankings: list[tuple[Sequence[int], set[int]]] = []

    await open_pool()
    try:
        for r in answerable:
            async with connection() as conn:
                cands = await service.retrieve(conn, r.question, top_k=k_retrieve)
            ranked = [c.chunk_id for c in cands]
            overall_rankings.append((ranked, r.gold_set))
            per_type[r.query_type].append((ranked, r.gold_set))
    finally:
        await close_pool()

    overall = aggregate(overall_rankings)
    rows: list[tuple[str, RetrievalScores]] = [("ALL", overall)]
    for qtype in sorted(per_type):
        rows.append((qtype, aggregate(per_type[qtype])))

    table = _scores_table(rows)
    print(f"\nRetrieval eval — config={config} — {overall.n} answerable "
          f"({skipped} unanswerable skipped)\n")
    print(table)
    if log:
        _append_log(config, goldset_path, embedder.name, overall, table)
        print(f"\nAppended to {EVAL_LOG}")


async def run_generation(config: str, goldset_path: str, log: bool) -> None:
    records = load_goldset(goldset_path)
    answerable = [r for r in records if r.is_answerable]
    unanswerable = [r for r in records if r.query_type == "unanswerable"]
    if not answerable:
        raise SystemExit("No answerable rows in the gold set.")

    embedder = get_embedder()
    use_hybrid, use_rerank = config_flags(config)
    service = build_retrieval_service(use_hybrid, use_rerank, embedder=embedder)
    pipeline = RAGPipeline(service, OllamaGenerator())
    judge = LocalJudge()

    samples: list[tuple[float, float, float, float]] = []
    refused = 0
    print(f"\nGeneration eval — config={config} — {len(answerable)} answerable + "
          f"{len(unanswerable)} unanswerable (local judge: {judge.model})\n")

    await open_pool()
    try:
        for i, r in enumerate(answerable, start=1):
            async with connection() as conn:
                answer, cands = await pipeline.answer(conn, r.question, top_k=settings.rerank_top_n)
            contexts = [c.text for c in cands]
            scored = await asyncio.to_thread(
                judge.score_sample, r.question, answer, contexts, r.reference_answer
            )
            samples.append(scored)
            print(f"  [{i}/{len(answerable)}] f={scored[0]:.2f} ar={scored[1]:.2f} "
                  f"cp={scored[2]:.2f} cr={scored[3]:.2f}  {r.question[:48]}")
        for r in unanswerable:
            async with connection() as conn:
                answer, _ = await pipeline.answer(conn, r.question, top_k=settings.rerank_top_n)
            if REFUSAL_TEXT.lower() in answer.lower():
                refused += 1
    finally:
        await close_pool()

    scores = aggregate_generation(samples)
    row = scores.as_row()
    refusal_line = f"refusal: {refused}/{len(unanswerable)} unanswerable correctly refused"
    table = (
        "| metric | value |\n|---|---|\n"
        f"| faithfulness | {row['faithfulness']} |\n"
        f"| answer_relevancy | {row['answer_relevancy']} |\n"
        f"| context_precision | {row['context_precision']} |\n"
        f"| context_recall | {row['context_recall']} |\n"
        f"| answerable n | {scores.n} |\n"
    )
    print(f"\n{table}\n{refusal_line}")
    if log:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        block = (
            f"\n### Generation — `{config}` — {stamp}\n"
            f"goldset: `{goldset_path}` · judge: `{judge.model}` (local)\n\n"
            f"{table}\n{refusal_line}\n"
        )
        Path(EVAL_LOG).parent.mkdir(parents=True, exist_ok=True)
        with open(EVAL_LOG, "a", encoding="utf-8") as f:
            f.write(block)
        print(f"\nAppended to {EVAL_LOG}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval.run_eval")
    parser.add_argument("--retrieval", action="store_true", help="run retrieval metrics")
    parser.add_argument(
        "--generation", action="store_true", help="run generation metrics (local LLM judge)"
    )
    parser.add_argument("--config", choices=RETRIEVAL_CONFIGS, default="dense")
    parser.add_argument("--goldset", default="eval/datasets/goldset.jsonl")
    parser.add_argument("--k-retrieve", type=int, default=10)
    parser.add_argument("--no-log", action="store_true", help="don't append to EVAL_LOG.md")
    args = parser.parse_args(argv)

    if not args.retrieval and not args.generation:
        parser.error("pass --retrieval and/or --generation")

    if args.retrieval:
        asyncio.run(
            run_retrieval(args.config, args.goldset, args.k_retrieve, log=not args.no_log)
        )
    if args.generation:
        asyncio.run(run_generation(args.config, args.goldset, log=not args.no_log))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
