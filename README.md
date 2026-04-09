# LLMOps RAG Pipeline — АО «Баян Сулу»

Полный LLMOps-цикл: Naive RAG → RAGAS → LangFuse Tracing → Prompt Management → Agentic RAG

---

## Стек

| Компонент | Технология |
|-----------|-----------|
| PDF Parser | DocLing (layout-aware, таблицы → Markdown) |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector DB | ChromaDB (persistent) |
| LLM | `gpt-4o-mini` |
| Evaluation | RAGAS (Faithfulness + Context Precision) |
| Tracing | LangFuse |
| Agentic RAG | LangGraph (retrieve → generate → reflect → reformulate) |
| UI | Gradio |

**Chunking:** Layout-aware, 1024 токена / overlap 200 (лучший результат по экспериментам)

---

## Структура проекта

```
tracing/
├── pyproject.toml         # Poetry зависимости
├── .env.example           # Шаблон переменных окружения
├── doc.pdf                # АО «Баян Сулу» годовой отчёт 2024 (15 стр.)
├── ragas_questions.json   # 20 вопросов с ground_truth
├── src/
│   ├── config.py          # Конфигурация, пути, дефолтные промпты
│   ├── ingestion.py       # DocLing → чанки → ChromaDB
│   ├── naive_rag.py       # Naive RAG + LangFuse трассировка
│   ├── evaluation.py      # RAGAS оценка + логирование в LangFuse
│   ├── agentic_rag.py     # LangGraph Agentic RAG
│   └── app.py             # Gradio UI
├── cache/                 # Кэш DocLing (auto)
├── chroma_db/             # ChromaDB хранилище (auto)
└── results/               # CSV с результатами RAGAS (auto)
```

---

## Быстрый старт

### 1. Установка зависимостей

```bash
poetry install
```

### 2. Переменные окружения

```bash
cp .env.example .env
```

Заполнить `.env`:

```env
OPENAI_API_KEY=sk-...

# LangFuse: cloud.langfuse.com → Settings → API Keys
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 3. Запуск

```bash
# Обычный запуск
poetry run python src/app.py

# С hot reload
poetry run gradio src/app.py
```

Открыть в браузере: **http://localhost:7860**

---

## Этапы работы

### Этап 1 — Ingestion (Tab 1)

Нажать **"▶ Parse PDF + Build Vector Store"**.

DocLing анализирует layout PDF → экспортирует в Markdown → layout-aware чанкинг (таблицы не разрываются) → эмбеддинги → ChromaDB.

### Этап 2 — Naive RAG + Трассировка (Tab 2)

1. Выбрать **Prompt version = 1**
2. Нажать **"▶ Run All 20 Questions"**
3. Каждый вызов трассируется в LangFuse (retriever span + LLM span)

### Этап 3 — RAGAS Оценка (Tab 3)

1. Выбрать **tag = v1** → нажать **"▶ Evaluate"**
2. Метрики `faithfulness` и `context_precision` логируются обратно к трейсам в LangFuse
3. Скриншот дашборда LangFuse — оценки напротив каждого из 20 запросов

### Этап 4 — Prompt Management V2 (Tab 2)

**Создать V2 в LangFuse UI:**
1. `cloud.langfuse.com → Prompts → Create`
2. Name: `rag-prompt`, Type: Text
3. Версия 1 — вставить содержимое `config.DEFAULT_PROMPT_V1`
4. Версия 2 — вставить содержимое `config.DEFAULT_PROMPT_V2` (few-shot примеры)

**Запустить с V2:**
1. Выбрать **Prompt version = 2** → **"▶ Run All 20 Questions"**
2. Код автоматически забирает промпт из LangFuse по API
3. Tab 3 → tag = v2 → Evaluate

### Этап 5 — Agentic RAG (Tab 4)

LangGraph граф из 4 нод:

```
START → retrieve → generate → reflect
reflect → "accept"           → END
        → "retry_retrieval"  → reformulate → retrieve
        → "retry_generation" → generate
        → attempt >= 3       → END (принудительно)
```

1. Запустить одиночный вопрос — видно количество итераций и решение Reflector
2. **"▶ Run All 20 Questions (Agentic)"** → Tab 3 → tag = v3 → Evaluate

### Этап 6 — Сравнение (Tab 3 → Compare)

После оценки всех трёх версий нажать **"▶ Compare All Versions"**:

| Конфигурация | Avg Faithfulness | Avg Context Precision |
|---|---|---|
| V1 (Naive RAG + prompt v1) | … | … |
| V2 (Naive RAG + prompt v2) | … | … |
| V3 (Agentic RAG + LangGraph) | … | … |

---

## LangFuse Prompt Management

Промпт V1 (базовый):

```
You are an assistant for АО «Баян Сулу» annual report Q&A.
Answer the question using ONLY the provided context...
```

Промпт V2 (улучшенный — few-shot + строгие инструкции):

```
You are a precise assistant...
## Few-shot examples:
...
Answer (based strictly on context above):
```

Код забирает промпт динамически:
```python
lf.get_prompt("rag-prompt", version=1)  # V1
lf.get_prompt("rag-prompt")             # latest (V2)
```

---

## Конфигурация чанкинга

На основе экспериментов из аналогичного проекта (9 конфигураций, greedy search):

| Параметр | Значение | Обоснование |
|----------|----------|-------------|
| Стратегия | Layout-Aware | Таблицы не разрываются → лучший Context Precision |
| Chunk size | 1024 токена | Оптимум: 512 теряет контекст таблиц, 2048 снижает Precision |
| Overlap | 200 токенов | Сохраняет связность между чанками |
| Top-K | 5 | k=10 добавляет шум, k=3 теряет релевантные чанки |
