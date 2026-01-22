from __future__ import annotations

import os
from typing import List, Optional

import requests
from openai import OpenAI

from .config import RagConfig
from .retrieve import RetrievedChunk


class AnswerGenerator:
    def __init__(self, config: RagConfig):
        self.config = config

    def _build_context(self, chunks: List[RetrievedChunk]) -> str:
        blocks = []
        for ch in chunks:
            header = f"[doc={ch.doc_id} version={ch.version} score={ch.score:.2f}]"
            blocks.append(f"{header}\n{ch.text}")
        return "\n\n".join(blocks)

    def _build_prompt(
        self,
        question: str,
        chunks: List[RetrievedChunk],
        as_of_version: Optional[str],
        version_range: Optional[tuple[str, str]],
    ) -> List[dict]:
        time_hint = ""
        if as_of_version:
            time_hint = f"Отвечай, как было на версии {as_of_version}. "
        if version_range:
            time_hint = f"Покажи, что изменилось между версиями {version_range[0]} и {version_range[1]}. "
        ctx = self._build_context(chunks)
        system = (
            "Ты помощник по changelog/версиям. Отвечай только по данным контекстов. "
            "Если информации нет, скажи, что нет данных. "
            "Всегда указывай, из каких версий взяты факты."
        )
        user = (
            f"{time_hint}Вопрос: {question}\n\n"
            f"Контексты:\n{ctx}\n\n"
            "Сформулируй краткий ответ и, если есть несколько версий, добавь мини-дифф."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _call_openai(self, messages: List[dict]) -> Optional[str]:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=self.config.openai_model,
            messages=messages,
            temperature=0.2,
        )
        return resp.choices[0].message.content

    def _call_ollama(self, messages: List[dict]) -> Optional[str]:
        url = f"http://{self.config.ollama_host}:{self.config.ollama_port}/api/chat"
        try:
            resp = requests.post(
                url,
                json={"model": self.config.ollama_model, "messages": messages, "stream": False},
                timeout=60,
            )
            if resp.status_code == 200:
                data = resp.json()
                return data.get("message", {}).get("content")
        except Exception:
            return None
        return None

    def generate(
        self,
        question: str,
        chunks: List[RetrievedChunk],
        as_of_version: Optional[str] = None,
        version_range: Optional[tuple[str, str]] = None,
    ) -> str:
        """Строит промпт с версиями, зовёт OpenAI/Ollama, есть текстовый фолбэк."""
        messages = self._build_prompt(question, chunks, as_of_version, version_range)
        answer = self._call_openai(messages)
        if not answer:
            answer = self._call_ollama(messages)
        if not answer:
            # Fallback: простая конкатенация
            answer = "Не удалось вызвать LLM. Основные факты из контекстов:\n"
            for ch in chunks:
                answer += f"- [{ch.version}] {ch.text[:200]}...\n"
        return answer

