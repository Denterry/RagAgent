# RAG Agent — Стратегия развития ИИ в России до 2030 года

Локальный RAG-агент, отвечающий на вопросы строго по одному PDF-документу.
Поддерживает Ollama и LM Studio в качестве backend-провайдеров.

---

## Архитектура

```
rag_agent/
  app/
    config.py           — настройки из .env
    logging_config.py   — логирование
    models/schemas.py   — Pydantic-схемы
    providers/          — LLM и embedding провайдеры (Ollama / LM Studio)
    ingestion/          — загрузка PDF, чанкинг, построение индекса
    retrieval/          — numpy-based векторный поиск, гибридный ранжировщик
    agent/              — классификатор вопросов, генератор ответов, постобработка
    services/           — QAService (весь пайплайн), BatchService
    api/                — FastAPI + шаблоны + статика
    utils/              — утилиты ввода/вывода, текста, хеширования
  scripts/              — CLI-скрипты
  data/
    raw/                — положи сюда PDF
    generated/
      indexes/          — сохранённый индекс (chunks.jsonl, embeddings.npy, ...)
      outputs/          — итоговые XLSX-файлы
  tests/                — pytest-тесты
  docs/                 — demo checklist
```

Пайплайн обработки вопроса:
1. **Retrieve** — dense cosine + lexical + entity-bonus hybrid scoring
2. **Classify** — определяет тип вопроса: `answerable / not_in_document / false_premise / prompt_injection / ambiguous`
3. **Answer** — генерирует ответ по retrieved-контексту
4. **Postprocess** — убирает воду, нормализует, обрезает

---

## Требования

- Python 3.11+
- [Ollama](https://ollama.ai) **или** [LM Studio](https://lmstudio.ai)

---

## Быстрый старт

### 1. Установка зависимостей

```bash
cd rag_agent
pip install -r requirements.txt
```

### 2. Конфигурация

```bash
cp .env.example .env
# Отредактируй .env — выбери провайдер и модели
```

### 3. Положи PDF

```
data/raw/Домашнее задание.pdf
```

PDF уже скопирован автоматически. Если нужно изменить путь — задай `PDF_PATH` в `.env`.

---

## Выбор провайдера и моделей

### Вариант A — Ollama

```bash
# Установить Ollama: https://ollama.ai
ollama pull qwen2.5:latest      # LLM
ollama pull bge-m3:latest       # Embeddings
```

В `.env`:
```
MODEL_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=qwen2.5:latest
EMBED_MODEL=bge-m3:latest
```

Проверить что Ollama работает:
```bash
curl http://localhost:11434/api/tags
```

### Вариант B — LM Studio

1. Скачать и запустить [LM Studio](https://lmstudio.ai)
2. Загрузить модель (например, Qwen2.5-7B-Instruct)
3. Нажать **Start Server** (Local Server → Start)

В `.env`:
```
MODEL_PROVIDER=lmstudio
LMSTUDIO_BASE_URL=http://localhost:1234/v1
LLM_MODEL=<имя модели из LM Studio>
EMBED_MODEL=<имя embedding модели>
```

---

## Команды

Все команды запускаются **из директории `rag_agent/`**.

### 1. Построить индекс

```bash
python -m scripts.build_index --pdf data/raw/Домашнее\ задание.pdf
```

Флаги:
- `--force` / `-f` — пересоздать даже если индекс актуален

Индекс сохраняется в `data/generated/indexes/`.
При повторном запуске с теми же параметрами — не пересчитывается.

### 2. Задать один вопрос

```bash
python -m scripts.ask --question "Что такое искусственный интеллект?"
python -m scripts.ask -q "Какие законы составляют правовую основу?" --debug
```

`--debug` покажет retrieved-чанки с оценками.

### 3. Прогнать batch (все 13 вопросов)

```bash
python -m scripts.run_batch \
  --input data/generated/test_questions.csv \
  --surname Тодоров \
  --name Денис
```

Результат: `data/generated/outputs/test_set_Тодоров_Денис.xlsx`

С `--debug` дополнительно сохранится debug CSV.

### 4. Запустить веб-интерфейс

```bash
python -m uvicorn app.api.main:app --reload --port 8000
```

Открыть: [http://localhost:8000](http://localhost:8000)

### 5. Smoke test

```bash
python -m scripts.smoke_test
# или без LLM-вызова:
python -m scripts.smoke_test --skip-llm
```

### 6. Pytest

```bash
pytest tests/ -v
```

---

## Итоговый XLSX

После batch-запуска файл находится по пути:
```
data/generated/outputs/test_set_<ФАМИЛИЯ>_<ИМЯ>.xlsx
```

Формат: две колонки — `question` и `answer`.

---

## Логи

Лог-файл: `data/generated/outputs/rag_agent.log`

---

## Как записать скринкаст

Смотри [`docs/demo_checklist.md`](docs/demo_checklist.md).

---

## Troubleshooting

**`Index not found`** → выполни `python -m scripts.build_index` сначала.

**`Ollama generation failed: Connection refused`** → убедись что Ollama запущен (`ollama serve`).

**`LM Studio embedding failed`** → убедись что в LM Studio загружена embedding-модель и сервер запущен.

**`PDF not found`** → проверь путь `PDF_PATH` в `.env` и наличие файла.

**`pydantic_settings not found`** → выполни `pip install pydantic-settings`.

**Ответы галлюцинируют** → снизь `TEMPERATURE` до `0.0`, уменьши `MAX_ANSWER_TOKENS`.
