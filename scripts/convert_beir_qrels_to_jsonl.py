"""
Конвертация BEIR qrels + queries -> jsonl для rag/eval.py

Ожидаемый формат BEIR:
- queries.tsv: <query_id>\t<query_text>
- qrels.tsv:   <query_id>\t0\t<doc_id>\t<relevance>

Как работает:
1) Читает queries и qrels.
2) Для каждого doc_id ищет все chunk_id в SQLite `chunks` (ингест уже должен быть сделан).
3) Пишет jsonl: {"query": "...", "relevant_ids": [chunk_ids...]}
   При желании добавляет версии: --as-of / --from / --to.

Пример:
python scripts/convert_beir_qrels_to_jsonl.py ^
  --queries data/beir/trec-covid/queries.tsv ^
  --qrels data/beir/trec-covid/qrels.tsv ^
  --sqlite data/metadata.sqlite ^
  --out data/eval/beir_like.jsonl
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Set


def read_queries(path: Path) -> Dict[str, str]:
    queries: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            qid, qtext = parts[0], parts[1]
            queries[qid] = qtext
    return queries


def read_qrels(path: Path) -> Dict[str, Set[str]]:
    qrels: Dict[str, Set[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            qid, _, doc_id, rel = parts
            try:
                rel_val = int(rel)
            except Exception:
                rel_val = 0
            if rel_val <= 0:
                continue
            qrels.setdefault(qid, set()).add(doc_id)
    return qrels


def doc_to_chunks(conn: sqlite3.Connection, doc_id: str) -> List[str]:
    cur = conn.execute(
        "SELECT chunk_id FROM chunks WHERE doc_id=? AND active=1",
        (doc_id,),
    )
    return [row[0] for row in cur.fetchall()]


def main():
    parser = argparse.ArgumentParser(description="Convert BEIR qrels to rag.eval jsonl")
    parser.add_argument("--queries", type=Path, required=True, help="Path to queries.tsv")
    parser.add_argument("--qrels", type=Path, required=True, help="Path to qrels.tsv")
    parser.add_argument("--sqlite", type=Path, required=True, help="Path to metadata sqlite (chunks)")
    parser.add_argument("--out", type=Path, required=True, help="Output jsonl path")
    parser.add_argument("--as-of", dest="as_of_version", default=None, help="Optional as_of_version for all samples")
    parser.add_argument("--from", dest="version_from", default=None, help="Optional version_from for all samples")
    parser.add_argument("--to", dest="version_to", default=None, help="Optional version_to for all samples")
    args = parser.parse_args()

    queries = read_queries(args.queries)
    qrels = read_qrels(args.qrels)
    conn = sqlite3.connect(args.sqlite)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.out.open("w", encoding="utf-8") as out_f:
        for qid, doc_ids in qrels.items():
            qtext = queries.get(qid)
            if not qtext:
                continue
            relevant_chunks: List[str] = []
            for doc_id in doc_ids:
                relevant_chunks.extend(doc_to_chunks(conn, doc_id))
            if not relevant_chunks:
                continue
            obj = {
                "query": qtext,
                "relevant_ids": list(relevant_chunks),
            }
            if args.as_of_version:
                obj["as_of_version"] = args.as_of_version
            if args.version_from:
                obj["version_from"] = args.version_from
            if args.version_to:
                obj["version_to"] = args.version_to
            out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            count += 1

    print(f"Written {count} lines to {args.out}")


if __name__ == "__main__":
    main()

