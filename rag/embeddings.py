from __future__ import annotations

from functools import lru_cache
from typing import List

import chromadb
from sentence_transformers import SentenceTransformer

from .config import RagConfig


@lru_cache(maxsize=1)
def get_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_texts(texts: List[str], model_name: str) -> List[List[float]]:
    model = get_embedder(model_name)
    return model.encode(texts, normalize_embeddings=True).tolist()


def get_chroma_client(cfg: RagConfig):
    """
    Возвращает клиента Chroma. При наличии переменных окружения
    RAG_CHROMA_HOST/PORT подключается к удалённому серверу, иначе
    создаёт локальное persistent-хранилище.
    """
    if cfg.chroma_host:
        return chromadb.HttpClient(
            host=cfg.chroma_host,
            port=cfg.chroma_port,
            ssl=cfg.chroma_ssl,
        )
    return chromadb.PersistentClient(path=str(cfg.chroma_dir))

