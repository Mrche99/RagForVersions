from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

from tqdm import tqdm

from .config import RagConfig
from .embeddings import embed_texts, get_chroma_client
from .utils import (
    chunk_text,
    normalize_text,
    parse_released_at,
    parse_version_from_name,
    sha256_text,
    version_to_sort_key,
)


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    version: str
    version_sort: int
    released_at: str | None
    path: str
    chunk_index: int
    text: str
    text_hash: str


class Ingestor:
    def __init__(self, config: RagConfig):
        self.config = config
        self.config.ensure_dirs()
        # Используем check_same_thread=False, т.к. FastAPI вызывает sync-ручки в threadpool.
        self.conn = sqlite3.connect(self.config.sqlite_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA foreign_keys=ON;")
        self._init_db()
        self.client = get_chroma_client(self.config)
        self.collection = self.client.get_or_create_collection("changelog")

    def _init_db(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS versions (
                doc_id TEXT NOT NULL,
                version TEXT NOT NULL,
                version_sort INTEGER NOT NULL,
                released_at TEXT,
                path TEXT,
                content_hash TEXT,
                active INTEGER DEFAULT 1,
                updated_at TEXT,
                PRIMARY KEY (doc_id, version)
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                version TEXT NOT NULL,
                version_sort INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                released_at TEXT,
                path TEXT,
                active INTEGER DEFAULT 1
            );
            """
        )
        self.conn.commit()

    def ingest_paths(self, paths: Iterable[Path]) -> dict:
        stats = {"skipped": 0, "updated": 0, "chunks": 0}
        for path in tqdm(list(paths), desc="ingest"):
            if not path.is_file():
                continue
            doc_id, version = self._infer_ids(path)
            with path.open("r", encoding="utf-8") as f:
                text = f.read()
            text = normalize_text(text)
            doc_hash = sha256_text(text)
            if self._is_same(doc_id, version, doc_hash):
                stats["skipped"] += 1
                continue
            chunks = self._make_chunks(
                doc_id=doc_id,
                version=version,
                text=text,
                released_at=None,
                path=str(path),
            )
            self._deactivate_old(doc_id, version)
            self._upsert_version(doc_id, version, doc_hash, path)
            self._upsert_chunks(chunks)
            stats["updated"] += 1
            stats["chunks"] += len(chunks)
        return stats

    def _infer_ids(self, path: Path) -> tuple[str, str]:
        version = parse_version_from_name(path) or "0.0.0"
        doc_id = path.stem.replace(" ", "_")
        return doc_id, version

    def _is_same(self, doc_id: str, version: str, doc_hash: str) -> bool:
        row = self.conn.execute(
            "SELECT content_hash FROM versions WHERE doc_id=? AND version=? AND active=1",
            (doc_id, version),
        ).fetchone()
        return bool(row and row[0] == doc_hash)

    def _deactivate_old(self, doc_id: str, version: str) -> None:
        self.conn.execute(
            "UPDATE versions SET active=0 WHERE doc_id=? AND version=?",
            (doc_id, version),
        )
        self.conn.execute(
            "UPDATE chunks SET active=0 WHERE doc_id=? AND version=?",
            (doc_id, version),
        )
        self.conn.commit()
        # Chroma требует один оператор, комбинируем фильтр через $and.
        self.collection.delete(where={"$and": [{"doc_id": doc_id}, {"version": version}]})

    def _make_chunks(
        self, doc_id: str, version: str, text: str, released_at: Optional[str], path: str
    ) -> List[DocumentChunk]:
        pieces = chunk_text(
            text, chunk_size=self.config.chunk_size, overlap=self.config.chunk_overlap
        )
        version_sort = version_to_sort_key(version)
        parsed_date = parse_released_at(released_at)
        chunks: List[DocumentChunk] = []
        for idx, piece in enumerate(pieces):
            chunk_id = f"{doc_id}:{version}:chunk-{idx}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    version=version,
                    version_sort=version_sort,
                    released_at=parsed_date,
                    path=path,
                    chunk_index=idx,
                    text=piece,
                    text_hash=sha256_text(piece),
                )
            )
        return chunks

    def _upsert_version(
        self, doc_id: str, version: str, doc_hash: str, path: Path, released_at: str | None = None
    ) -> None:
        version_sort = version_to_sort_key(version)
        self.conn.execute(
            """
            INSERT INTO versions (doc_id, version, version_sort, released_at, path, content_hash, active, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            ON CONFLICT(doc_id, version)
            DO UPDATE SET
                version_sort=excluded.version_sort,
                released_at=excluded.released_at,
                path=excluded.path,
                content_hash=excluded.content_hash,
                active=1,
                updated_at=excluded.updated_at;
            """,
            (
                doc_id,
                version,
                version_sort,
                released_at,
                str(path),
                doc_hash,
                datetime.utcnow().isoformat(),
            ),
        )
        self.conn.commit()

    def _upsert_chunks(self, chunks: List[DocumentChunk]) -> None:
        if not chunks:
            return
        with self.conn:
            for ch in chunks:
                self.conn.execute(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, version, version_sort, chunk_index, text, text_hash, released_at, path, active)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        text=excluded.text,
                        text_hash=excluded.text_hash,
                        version_sort=excluded.version_sort,
                        chunk_index=excluded.chunk_index,
                        released_at=excluded.released_at,
                        path=excluded.path,
                        active=1;
                    """,
                    (
                        ch.chunk_id,
                        ch.doc_id,
                        ch.version,
                        ch.version_sort,
                        ch.chunk_index,
                        ch.text,
                        ch.text_hash,
                        ch.released_at,
                        ch.path,
                    ),
                )

        embeddings = embed_texts([c.text for c in chunks], self.config.embedding_model)
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "version": c.version,
                    "version_sort": c.version_sort,
                    # Chroma не любит None в метаданных, пишем пустую строку если нет даты.
                    "released_at": c.released_at or "",
                    "chunk_index": c.chunk_index,
                    "path": c.path,
                }
                for c in chunks
            ],
            documents=[c.text for c in chunks],
        )


def iter_docs_from_dir(path: Path) -> Iterable[Path]:
    for ext in ("*.md", "*.txt", "*.rst"):
        yield from path.glob(ext)

