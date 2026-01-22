from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

from .config import RagConfig
from .retrieve import Retriever


@dataclass
class EvalSample:
    query: str
    relevant_ids: List[str]
    as_of_version: str | None = None
    version_from: str | None = None
    version_to: str | None = None


def load_samples(path: Path) -> List[EvalSample]:
    samples: List[EvalSample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            samples.append(
                EvalSample(
                    query=obj["query"],
                    relevant_ids=obj.get("relevant_ids", []),
                    as_of_version=obj.get("as_of_version"),
                    version_from=obj.get("version_from"),
                    version_to=obj.get("version_to"),
                )
            )
    return samples


def dcg(rels: Sequence[int]) -> float:
    import math

    return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(rels))


def ndcg(rels: Sequence[int]) -> float:
    ideal = sorted(rels, reverse=True)
    denom = dcg(ideal) or 1e-6
    return dcg(rels) / denom


def evaluate_retrieval(samples: List[EvalSample], retriever: Retriever, k: int = 10) -> dict:
    recalls: List[float] = []
    ndcgs: List[float] = []
    for sample in samples:
        hits = retriever.search(
            question=sample.query,
            as_of_version=sample.as_of_version,
            version_from=sample.version_from,
            version_to=sample.version_to,
            top_k=k,
        )
        ids = [h.chunk_id for h in hits]
        rels = [1 if cid in sample.relevant_ids else 0 for cid in ids]
        recall = sum(rels) / max(1, len(sample.relevant_ids))
        recalls.append(recall)
        ndcgs.append(ndcg(rels))
    return {
        "recall@k": sum(recalls) / len(recalls) if recalls else 0.0,
        "ndcg@k": sum(ndcgs) / len(ndcgs) if ndcgs else 0.0,
    }


def main():
    cfg = RagConfig.from_env()
    retriever = Retriever(cfg)
    data_path = Path("data/eval/beir_like.jsonl")
    if not data_path.exists():
        print("Нет файла с примерами для оценки:", data_path)
        return
    samples = load_samples(data_path)
    report = evaluate_retrieval(samples, retriever, k=cfg.fused_top_k)
    print("Оценка retrieval:", report)


if __name__ == "__main__":
    main()

