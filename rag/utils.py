from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Tuple


@dataclass
class VersionInfo:
    doc_id: str
    version: str
    released_at: str | None


VERSION_RE = re.compile(r"v?(\d+)(?:\.(\d+))?(?:\.(\d+))?", re.IGNORECASE)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    words = text.split()
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk_words = words[start:end]
        if chunk_words:
            chunks.append(" ".join(chunk_words))
        if end == len(words):
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


def parse_version_from_name(path: Path) -> str | None:
    match = VERSION_RE.search(path.name)
    if not match:
        return None
    parts = [p for p in match.groups() if p is not None]
    return ".".join(parts)


def version_to_sort_key(version: str) -> int:
    """Преобразуем 1.2.3 -> 1_002_003 для сравнения."""
    match = VERSION_RE.search(version)
    if not match:
        return 0
    major = int(match.group(1) or 0)
    minor = int(match.group(2) or 0)
    patch = int(match.group(3) or 0)
    return major * 1_000_000 + minor * 1_000 + patch


def parse_released_at(text: str | None) -> str | None:
    if not text:
        return None
    try:
        # try ISO first
        dt = datetime.fromisoformat(text)
        return dt.date().isoformat()
    except Exception:
        return None


def tokenize(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())

