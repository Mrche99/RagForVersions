from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from .config import RagConfig
from .embeddings import get_chroma_client
from .utils import tokenize, version_to_sort_key


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    version: str
    version_sort: int
    text: str
    path: str | None
    score: float
    bm25: float
    dense: float


class Retriever:
    def __init__(self, config: RagConfig):
        self.config = config
        self.client = get_chroma_client(config)
        self.collection = self.client.get_or_create_collection("changelog")
        # SQLite коннект разрешаем использовать из threadpool FastAPI.
        self.conn = sqlite3.connect(self.config.sqlite_path, check_same_thread=False)

    def _fetch_rows(
        self, as_of: Optional[str], range_from: Optional[str], range_to: Optional[str]
    ) -> List[Dict]:
        clauses = ["active=1"]
        params: List[int] = []
        if as_of:
            clauses.append("version_sort <= ?")
            params.append(version_to_sort_key(as_of))
        if range_from:
            clauses.append("version_sort >= ?")
            params.append(version_to_sort_key(range_from))
        if range_to:
            clauses.append("version_sort <= ?")
            params.append(version_to_sort_key(range_to))
        where_sql = " AND ".join(clauses)
        cur = self.conn.execute(
            f"""
            SELECT chunk_id, doc_id, version, version_sort, text, path
            FROM chunks
            WHERE {where_sql}
            """,
            params,
        )
        keys = ["chunk_id", "doc_id", "version", "version_sort", "text", "path"]
        return [dict(zip(keys, row)) for row in cur.fetchall()]

    def _bm25_rank(self, question: str, rows: List[Dict]) -> Dict[str, float]:
        if not rows:
            return {}
        corpus = [tokenize(r["text"]) for r in rows]
        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores(tokenize(question))
        return {rows[i]["chunk_id"]: float(scores[i]) for i in range(len(rows))}

    def _dense_rank(
        self,
        question: str,
        as_of: Optional[str],
        range_from: Optional[str],
        range_to: Optional[str],
    ) -> Dict[str, float]:
        where = {"active": 1}
        if as_of:
            where["version_sort"] = {"$lte": version_to_sort_key(as_of)}
        if range_from or range_to:
            bounds = {}
            if range_from:
                bounds["$gte"] = version_to_sort_key(range_from)
            if range_to:
                bounds["$lte"] = version_to_sort_key(range_to)
            where["version_sort"] = bounds

        try:
            res = self.collection.query(
                query_texts=[question],
                n_results=self.config.dense_top_k,
                where=where,
            )
        except Exception:
            return {}
        ids = res.get("ids", [[]])[0]
        scores = res.get("distances", [[]])[0] or res.get("embeddings", [[]])[0]
        dense_scores: Dict[str, float] = {}
        for i, cid in enumerate(ids):
            if cid is None:
                continue
            # chroma returns distance; convert to similarity
            dist = scores[i] if i < len(scores) else 0.0
            dense_scores[cid] = 1 - float(dist)
        return dense_scores

    def _fuse(self, bm25: Dict[str, float], dense: Dict[str, float]) -> Dict[str, Dict[str, float]]:
        # Простое гибридное объединение: нормируем обе метрики и суммируем с весами.
        combined: Dict[str, Dict[str, float]] = {}
        bm_max = max(bm25.values()) if bm25 else 1.0
        de_max = max(dense.values()) if dense else 1.0
        if bm_max == 0:
            bm_max = 1.0
        if de_max == 0:
            de_max = 1.0
        for cid, sc in bm25.items():
            combined.setdefault(cid, {"bm25": 0.0, "dense": 0.0})
            combined[cid]["bm25"] = sc / bm_max
        for cid, sc in dense.items():
            combined.setdefault(cid, {"bm25": 0.0, "dense": 0.0})
            combined[cid]["dense"] = sc / de_max
        return combined

    def _rerank(self, question: str, chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
        if not self.config.use_rerank or not self.config.rerank_model:
            return chunks
        if not chunks:
            return chunks
        model = CrossEncoder(self.config.rerank_model)
        pairs = [(question, c.text) for c in chunks]
        scores = model.predict(pairs)
        for chunk, score in zip(chunks, scores):
            chunk.score = float(score)
        return sorted(chunks, key=lambda c: c.score, reverse=True)

    def search(
        self,
        question: str,
        as_of_version: Optional[str] = None,
        version_from: Optional[str] = None,
        version_to: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Временной поиск: фильтр по версиям + BM25 + dense + опц. rerank."""
        rows = self._fetch_rows(as_of_version, version_from, version_to)
        bm25_scores = self._bm25_rank(question, rows)
        dense_scores = self._dense_rank(question, as_of_version, version_from, version_to)
        fused = self._fuse(bm25_scores, dense_scores)
        items: List[RetrievedChunk] = []
        for row in rows:
            cid = row["chunk_id"]
            scs = fused.get(cid)
            if not scs:
                continue
            combined_score = 0.4 * scs["bm25"] + 0.6 * scs["dense"]
            items.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=row["doc_id"],
                    version=row["version"],
                    version_sort=row["version_sort"],
                    text=row["text"],
                    path=row.get("path"),
                    score=combined_score,
                    bm25=scs["bm25"],
                    dense=scs["dense"],
                )
            )
        items = sorted(items, key=lambda c: c.score, reverse=True)
        if top_k is None:
            top_k = self.config.fused_top_k
        items = items[:top_k]
        items = self._rerank(question, items)
        return items

