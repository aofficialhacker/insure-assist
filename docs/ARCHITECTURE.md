# Architecture

## 1. Components

```text
┌───────────────────────── Ingestion (insure-assist-ingest) ──────────────────────────┐
│ PDF ─► PyMuPDF rawdict ─► reading order ─► cleaning ─► page Documents ─► chunks     │
│        (character      (column-aware,    (headers/footers, NFKC,                     │
│         positions)      full-width        letter-spacing, rupee font)                │
│                         blocks)                                                       │
│ chunks ─► embeddings ─► PostgreSQL: documents + chunks (vector + tsvector)           │
└──────────────────────────────────────────────────────────────────────────────────────┘
┌───────────────────────── Question (insure-assist-agent) ────────────────────────────┐
│ LangGraph StateGraph ─► nodes call: search.py, rerank.py, answer.py, tools.py         │
│ PostgreSQL checkpointer ─► one persisted state per conversation thread                │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

## 2. Data model (PostgreSQL 17 + pgvector)

| Table | Purpose | Key columns |
|---|---|---|
| `plans` | Catalog of insurers and plans | `insurer`, `plan_name`, display names |
| `documents` | One row per PDF | `sha256`, `doc_type`, `page_count`, `pipeline_version`, FK to `plans` |
| `chunks` | Searchable text | `page`, `content`, `embedding_model`, `embedding vector(384)` + **HNSW**, `tsv tsvector` (generated) + **GIN** |
| `plan_facts` | Verified structured facts | `fact_key`, `value_text`, `value_number`, `source_page`, `source_quote`, `status` (pending / verified / rejected) |
| `handover_requests` | Requests for a person | `thread_id`, `question`, `contact`, `status` |
| `schema_migrations` | Applied migrations | `version` |
| LangGraph checkpoint tables | Conversation state | managed by `PostgresSaver.setup()` |

Migrations are numbered SQL files applied in one transaction under `pg_advisory_xact_lock`, so several
application instances starting together cannot race.

## 3. Ingestion

1. **Reading order.** Text blocks are read with their coordinates; blocks are grouped into left and right
   columns and emitted column by column, with full-width blocks (titles, tables) acting as separators.
2. **Cleaning.** Lines repeated on 60%+ of pages (headers, footers, UIN codes) and page-number lines are
   removed; text is NFKC-normalised (typographic ligatures such as "ﬁ" become "fi"); letter-spaced words
   ("t o t h e") are rejoined using character gaps; a legacy rupee glyph mapped to a backtick is repaired.
3. **Chunking.** One LangChain `Document` per page keeps page numbers exact; `RecursiveCharacterTextSplitter`
   (1200 / 150) prefers paragraph, line and sentence boundaries.
4. **Idempotency.** A document is skipped only when its SHA-256, the embedding model and the
   `PIPELINE_VERSION` all match; otherwise its rows are replaced in a single transaction. Embedding runs
   before the transaction opens, so no locks are held during model calls.

## 4. Retrieval

- **Vector search**: cosine distance on the HNSW index, filtered to vectors from the current embedding model.
- **Keyword search**: `websearch_to_tsquery('english', ...)` against the generated `tsvector`.
- **Hybrid**: both candidate lists (40 each) fused in one SQL statement with Reciprocal Rank Fusion
  (`1 / (60 + rank)`), optionally scoped to selected plans. `hnsw.iterative_scan` keeps filtered vector
  search from returning too few rows.
- **Reranking**: the top 20 hybrid candidates are scored by a cross-encoder; the best 5 are kept.

## 5. Agent graph

```mermaid
flowchart TD
    START((start)) --> router
    router -->|policy_question| retrieve
    router -->|compare_plans| facts_lookup
    router -->|handover| handover
    router -->|greeting| greet
    router -->|clarify| clarify
    router -->|off_topic| refuse
    retrieve --> grade
    grade -->|relevant chunks| generate
    grade -->|none, first attempt| rewrite
    rewrite --> retrieve
    facts_lookup -->|every plan covered| facts_answer
    facts_lookup -->|"Send x N (plans missing a fact)"| retrieve_plan
    retrieve_plan --> generate
    generate --> END((end))
    facts_answer --> END
    handover --> END
    greet --> END
    clarify --> END
    refuse --> END
```

| Node | What it does |
|---|---|
| `router` | One structured-output LLM call: standalone question (resolves follow-ups from history), route, plans named (validated against the catalog), clean search query |
| `retrieve` / `retrieve_plan` | Reranked hybrid search; `retrieve_plan` runs once per plan in parallel via `Send` |
| `grade` | LLM keeps only chunks that help answer; `rewrite` retries once with policy terminology |
| `facts_lookup` | `bind_tools([lookup_plan_facts])`: the model may call the tool once per fact asked about |
| `facts_answer` | Deterministic answer from verified rows; no LLM generation |
| `generate` | Grounded answer; on comparisons, verified facts are passed first as sources |
| `handover` | `interrupt()` for contact details, validation with up to 3 attempts, request written after the interrupts |

**State and reducers.** `messages` uses `add_messages` and persists across turns; per-turn lists
(retrieved chunks from parallel tasks, timings, token usage, tried queries) use a reducer that appends
during a turn and resets when a new question starts, so data from one question never leaks into the next.

## 6. Reliability and safety

- **Grounding**: answers cite numbered sources; citations pointing at sources that were not retrieved are
  dropped, and an answer claiming `found` without a valid citation becomes *not found*.
- **Extraction checks**: every LLM-extracted fact carries a verbatim quote that must exist in the cited
  chunk; a person verifies each fact before it can be served.
- **Tool safety**: the model only proposes arguments; the tool's schema limits them, the SQL is fixed and
  parameterised, and it runs under `SET LOCAL ROLE facts_reader` (SELECT on two tables only).
- **Prompt rules**: sources are data, not instructions; a definition of a term is not evidence of cover;
  comparisons name every plan without evidence.
- **Privacy**: handover contact details are validated and masked on every screen and log line.
- **Rate limiting**: one shared token bucket paces all LLM calls under the provider's quota.

## 7. Configuration and providers

`Settings` (pydantic-settings) validates configuration at startup, for example that the embedding
dimension matches the selected embedding model. LLM and embedding providers are selected by
`LLM_PROVIDER` / `EMBED_PROVIDER`; the rest of the code depends only on LangChain's `BaseChatModel`
and `Embeddings` interfaces. Switching embedding models requires a migration to the new vector size and
a re-ingest, which the stored `embedding_model` column makes explicit.
