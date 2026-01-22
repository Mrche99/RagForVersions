# RAG по changelog/версиям

Мини-пайплайн на Python: инкрементальная индексация версий, временно-осознанный поиск (BM25 + dense), генерация с малыми моделями и FastAPI.

## Установка (локально)
```bash
python -m venv .venv && source .venv/bin/activate  # PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

## Быстрый старт
1) Подготовьте файлы changelog (md/txt) в `data/raw/` или любой папке.
2) Запустите сервер:
```bash
uvicorn api.main:app --reload
```
3) Ингест через API:
```bash
curl -X POST http://localhost:8000/ingest -H "Content-Type: application/json" -d "{\"paths\": [\"data/raw\"]}"
```
4) Запрос:
```bash
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d "{\"question\": \"Что было в 1.2 и как изменилось к 1.5?\", \"version_from\": \"1.2\", \"version_to\": \"1.5\"}"
```

## Docker / Compose
```bash
docker compose up -d --build
# API: http://localhost:8000
# Chroma (server): http://localhost:8001
# Ollama: http://localhost:11434
```
Данные монтируются в `./data` (SQLite + локальный кэш), Chroma хранит своё в `chroma-data` томе.

## Конфиг
Все ключевые параметры задаются через env:
- `RAG_EMBED_MODEL` (по умолчанию `intfloat/multilingual-e5-base`)
- `RAG_RERANK_MODEL`, `RAG_USE_RERANK=true|false`
- `RAG_DATA_DIR`, `RAG_CHROMA_DIR`, `RAG_SQLITE_PATH`
- `RAG_CHROMA_HOST`, `RAG_CHROMA_PORT`, `RAG_CHROMA_SSL` — для подключения к Chroma-серверу (в docker-compose это `chroma:8000`)
- `OPENAI_API_KEY` или локальный Ollama (`RAG_OLLAMA_MODEL`)

## Оценка
Соберите примеры в `data/eval/beir_like.jsonl` (jsonl с полями `query`, `relevant_ids`, опц. `as_of_version` / `version_from` / `version_to`) и выполните:
```bash
python -m rag.eval
```

### Пример beir_like.jsonl
См. `data/eval/beir_like.example.jsonl` — три строки с вопросами и chunk_id.

### Как конвертировать BEIR qrels -> jsonl
После того как корпус BEIR проиндексирован (ингест сделан), используйте скрипт:
```bash
python scripts/convert_beir_qrels_to_jsonl.py \
  --queries data/beir/trec-covid/queries.tsv \
  --qrels data/beir/trec-covid/qrels.tsv \
  --sqlite data/metadata.sqlite \
  --out data/eval/beir_like.jsonl
```
Скрипт:
- читает queries/qrels из BEIR;
- для каждого doc_id ищет все chunk_id в SQLite (`chunks`, active=1);
- пишет jsonl, совместимый с `rag/eval.py`.

