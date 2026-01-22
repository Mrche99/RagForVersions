from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from rag.config import RagConfig
from rag.generate import AnswerGenerator
from rag.ingest import Ingestor, iter_docs_from_dir
from rag.retrieve import Retriever

cfg = RagConfig.from_env()
cfg.ensure_dirs()

ingestor = Ingestor(cfg)
retriever = Retriever(cfg)
generator = AnswerGenerator(cfg)

app = FastAPI(title="Changelog RAG", version="0.1.0")


class IngestRequest(BaseModel):
    paths: List[str]


class QueryRequest(BaseModel):
    question: str
    as_of_version: Optional[str] = None
    version_from: Optional[str] = None
    version_to: Optional[str] = None
    top_k: Optional[int] = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest):
    files: List[Path] = []
    for p in req.paths:
        pth = Path(p)
        if pth.is_dir():
            files.extend(list(iter_docs_from_dir(pth)))
        elif pth.is_file():
            files.append(pth)
    stats = ingestor.ingest_paths(files)
    return {"stats": stats}


@app.post("/query")
def query(req: QueryRequest):
    hits = retriever.search(
        question=req.question,
        as_of_version=req.as_of_version,
        version_from=req.version_from,
        version_to=req.version_to,
        top_k=req.top_k,
    )
    answer = generator.generate(
        question=req.question,
        chunks=hits,
        as_of_version=req.as_of_version,
        version_range=(req.version_from, req.version_to)
        if req.version_from or req.version_to
        else None,
    )
    return {
        "answer": answer,
        "contexts": [
            {
                "chunk_id": h.chunk_id,
                "doc_id": h.doc_id,
                "version": h.version,
                "score": h.score,
                "bm25": h.bm25,
                "dense": h.dense,
                "path": h.path,
                "text": h.text,
            }
            for h in hits
        ],
    }


# Запуск: uvicorn api.main:app --reload

