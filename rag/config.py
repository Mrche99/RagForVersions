from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RagConfig:
    """
    Базовый конфиг для пайплайна RAG.
    """

    data_dir: Path = Path("data")
    chroma_dir: Path = data_dir / "chroma"
    chroma_host: str | None = None
    chroma_port: int = 8000
    chroma_ssl: bool = False
    sqlite_path: Path = data_dir / "metadata.sqlite"

    chunk_size: int = 900
    chunk_overlap: int = 120

    embedding_model: str = "intfloat/multilingual-e5-base"
    rerank_model: str | None = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_rerank: bool = False

    dense_top_k: int = 12
    bm25_top_k: int = 12
    fused_top_k: int = 10

    openai_model: str = "gpt-4o-mini"
    ollama_model: str = "llama3.2:3b"
    ollama_host: str = "localhost"
    ollama_port: int = 11434

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        # При удалённом Chroma локальная папка не обязательна, но не мешает.
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def from_env() -> "RagConfig":
        cfg = RagConfig()
        cfg.embedding_model = os.getenv("RAG_EMBED_MODEL", cfg.embedding_model)
        cfg.rerank_model = os.getenv("RAG_RERANK_MODEL", cfg.rerank_model)
        cfg.use_rerank = os.getenv("RAG_USE_RERANK", "false").lower() == "true"
        cfg.openai_model = os.getenv("RAG_OPENAI_MODEL", cfg.openai_model)
        cfg.ollama_model = os.getenv("RAG_OLLAMA_MODEL", cfg.ollama_model)
        cfg.ollama_host = os.getenv("RAG_OLLAMA_HOST", cfg.ollama_host)
        cfg.ollama_port = int(os.getenv("RAG_OLLAMA_PORT", cfg.ollama_port))
        cfg.data_dir = Path(os.getenv("RAG_DATA_DIR", cfg.data_dir))
        cfg.chroma_dir = Path(os.getenv("RAG_CHROMA_DIR", cfg.chroma_dir))
        cfg.sqlite_path = Path(os.getenv("RAG_SQLITE_PATH", cfg.sqlite_path))
        cfg.chroma_host = os.getenv("RAG_CHROMA_HOST") or None
        cfg.chroma_port = int(os.getenv("RAG_CHROMA_PORT", cfg.chroma_port))
        cfg.chroma_ssl = os.getenv("RAG_CHROMA_SSL", "false").lower() == "true"
        return cfg

