"""CLI to author + validate the gold set against ingested chunks.

  python -m eval.authoring search "question text" [--k 10]
  python -m eval.authoring validate eval/datasets/goldset.jsonl
  python -m eval.authoring template eval/datasets/goldset.jsonl

`search` runs dense retrieval so you can read candidate passages and copy their real
chunk ids. `validate` confirms every gold_chunk_id exists and matches its gold_doc_id.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from psycopg import Connection

from app.config import settings
from app.db import sync_connection
from app.embedders import get_embedder
from eval.goldset import ALLOWED_QUERY_TYPES, GoldRecord, load_goldset

_TEMPLATE = [
    {
        "question": "What sensor modality does the paper use for obstacle detection?",
        "reference_answer": "It uses a forward-facing LiDAR fused with a stereo depth camera.",
        "gold_doc_id": "your_paper.pdf",
        "gold_chunk_ids": [0, 0],
        "query_type": "factoid",
    },
    {
        "question": "An unanswerable question not covered by the corpus.",
        "reference_answer": "",
        "gold_doc_id": "",
        "gold_chunk_ids": [],
        "query_type": "unanswerable",
    },
]


def cmd_search(query: str, k: int) -> int:
    embedder = get_embedder()
    qv = embedder.embed_query(query)
    with sync_connection() as conn:
        conn.execute(f"SET hnsw.ef_search = {int(settings.hnsw_ef_search)}")
        rows = conn.execute(
            "SELECT id, doc_id, chunk_index, 1 - (embedding <=> %s) AS score, text "
            "FROM chunks WHERE embed_model = %s ORDER BY embedding <=> %s LIMIT %s",
            (qv, embedder.name, qv, k),
        ).fetchall()
    if not rows:
        print("No chunks found — did you run `make ingest`?")
        return 1
    print(f"\nTop {len(rows)} for: {query!r}\n")
    for cid, doc_id, idx, score, text in rows:
        snippet = " ".join(text.split())[:200]
        print(f"  id={cid}  doc={doc_id}  chunk_index={idx}  score={score:.4f}")
        print(f"      {snippet}...\n")
    return 0


def _validate(
    conn: Connection, records: list[GoldRecord]
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    for i, r in enumerate(records):
        tag = f"row {i} ({r.query_type})"
        if r.query_type not in ALLOWED_QUERY_TYPES:
            errors.append(f"{tag}: query_type not in {sorted(ALLOWED_QUERY_TYPES)}")
        if r.query_type == "unanswerable":
            if r.gold_chunk_ids:
                errors.append(f"{tag}: unanswerable must have empty gold_chunk_ids")
            continue
        if not r.gold_chunk_ids:
            errors.append(f"{tag}: answerable row needs gold_chunk_ids")
            continue
        found = {
            row[0]: row[1]
            for row in conn.execute(
                "SELECT id, doc_id FROM chunks WHERE id = ANY(%s)", (r.gold_chunk_ids,)
            ).fetchall()
        }
        for cid in r.gold_chunk_ids:
            if cid not in found:
                errors.append(f"{tag}: gold_chunk_id {cid} not found in DB")
            elif r.gold_doc_id and found[cid] != r.gold_doc_id:
                warnings.append(
                    f"{tag}: chunk {cid} is in {found[cid]!r}, not gold_doc_id {r.gold_doc_id!r}"
                )
    return errors, warnings


def cmd_validate(path: str) -> int:
    records = load_goldset(path)
    counts: dict[str, int] = {}
    for r in records:
        counts[r.query_type] = counts.get(r.query_type, 0) + 1
    with sync_connection() as conn:
        errors, warnings = _validate(conn, records)
    print(f"\nLoaded {len(records)} rows: {counts}")
    for w in warnings:
        print(f"  WARN  {w}")
    for e in errors:
        print(f"  ERROR {e}")
    if errors:
        print(f"\nFAILED: {len(errors)} error(s), {len(warnings)} warning(s).")
        return 1
    print(f"\nOK: {len(records)} rows valid ({len(warnings)} warning(s)).")
    return 0


def cmd_template(path: str) -> int:
    p = Path(path)
    if p.exists():
        print(f"Refusing to overwrite existing {p}")
        return 1
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for obj in _TEMPLATE:
            f.write(json.dumps(obj) + "\n")
    print(f"Wrote template to {p} — edit it, then `validate`.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval.authoring")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("search", help="dense-search ingested chunks for candidate gold ids")
    s.add_argument("query")
    s.add_argument("--k", type=int, default=10)

    v = sub.add_parser("validate", help="validate a goldset.jsonl against the DB")
    v.add_argument("path")

    t = sub.add_parser("template", help="write a starter goldset.jsonl")
    t.add_argument("path")

    args = parser.parse_args(argv)
    if args.command == "search":
        return cmd_search(args.query, args.k)
    if args.command == "validate":
        return cmd_validate(args.path)
    if args.command == "template":
        return cmd_template(args.path)
    return 2


if __name__ == "__main__":
    sys.exit(main())
