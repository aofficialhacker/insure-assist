# InsureAssist

**Agentic RAG assistant that answers health-insurance policy questions with page-level citations.**

[![CI](https://github.com/aofficialhacker/insure-assist/actions/workflows/ci.yml/badge.svg)](https://github.com/aofficialhacker/insure-assist/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Health-insurance policy wordings run to 30-70 pages of dense legal text per plan, and customers, advisors
and operations teams constantly need answers like *"Is cataract surgery covered under ReAssure 2.0, and
after how long?"* or *"Compare the pre-existing disease waiting period across plans."*
InsureAssist answers these from the insurers' own documents, cites the exact page, says plainly when the
documents don't cover something, and hands the conversation to a person when it needs one.

---

## Highlights

- **LangGraph multi-route agent**: an LLM router with structured output sends each question down the right
  path (single-plan question, cross-plan comparison, human handover, clarification), with typed state and
  reducers, conditional edges, a bounded retry loop and parallel fan-out.
- **Hybrid retrieval**: pgvector semantic search + PostgreSQL full-text search fused with
  **Reciprocal Rank Fusion**, then a **cross-encoder reranker**, with metadata filtering per plan.
- **Tool calling over verified data**: plan comparisons call a `lookup_plan_facts` tool backed by a
  human-reviewed facts table: fixed, parameterised SQL executed under a **read-only database role**.
  Fully covered comparisons answer in **~3 s instead of ~8 s**.
- **Grounded answers**: structured output (`found / answer / cited_sources`), citation validation against
  the sources actually retrieved, and an explicit *not found* path instead of guessing.
- **Conversation memory and human-in-the-loop**: a PostgreSQL checkpointer persists every thread; follow-ups
  are rewritten into standalone questions; claims and complaints pause the graph with `interrupt()` and
  resume with the user's validated contact details.
- **Production-grade ingestion**: column-aware PDF parsing from character coordinates, header/footer
  removal, Unicode normalisation and repair of letter-spaced text; idempotent, versioned, one transaction
  per document.
- **Engineering hygiene**: migrations under an advisory lock, `uv` lockfile, ruff (incl. security rules),
  gitleaks secret scanning, SHA-pinned GitHub Actions, 65 tests.

## Demo

Real output from the CLI (`uv run insure-assist-agent ...`).

**Comparison answered from verified facts via tool calling:**
```text
Q: Compare the pre-existing disease waiting period of all plans
route: compare_plans   tool calls: lookup_plan_facts for ['ped_waiting']   answered by: verified facts

Pre-existing disease waiting period, from verified plan facts:
- Care Health Insurance Care Supreme: 36 months (care_care-supreme_brochure.pdf, page 4)
- HDFC ERGO my:Optima Secure: 36 months (hdfcergo_optima-secure_brochure.pdf, page 19)
- Niva Bupa ReAssure 2.0: 36 months (nivabupa_reassure-2_wording.pdf, page 14)
- Star Health Family Health Optima: 36 months (star_family-health-optima_brochure.pdf, page 13)

total 3315 ms | LLM calls: router 442+103, facts_lookup 338+20 tokens
```

**Conversation memory (three separate processes, one thread):**
```text
Q: What is the pre-existing disease waiting period in Care Supreme?
A: ... 36 months [1].

Q: and for HDFC?
understood as: What is the pre-existing disease waiting period in HDFC ERGO my:Optima Secure?
A: ... 36 months of continuous coverage ... unless modified through optional covers [1][2][3].

Q: Can I reduce it?
understood as: Can I reduce the pre-existing disease waiting period in HDFC ERGO my:Optima Secure?
A: Yes, by availing the optional cover at policy inception: from 36 months to 24 months or 12 months [2].
```

**Grounded single-plan answer (query rewritten by the router, chunks graded before answering):**
```text
Q: Is cataract surgery covered under Niva Bupa ReAssure?
route: policy_question   plans: ['nivabupa/reassure-2']   search query: 'cataract surgery cover'

A: Under the Niva Bupa ReAssure 2.0 plan, cataract is listed under specific diseases/procedures subject to
   a 24-month waiting period, and for cataract the insurer will pay only for Mono-focal Lens for Sum Insured
   up to 10 lacs [1][2][3].
Sources: [1] wording p.15  [2] wording p.6  [3] wording p.15
```

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        PDF[Policy PDFs] --> Parse[Column-aware parsing<br/>cleaning, normalisation]
        Parse --> Chunk[Page-level chunks<br/>with metadata]
        Chunk --> Embed[Embeddings]
        Embed --> PG[(PostgreSQL<br/>pgvector + full-text)]
        Chunk -. LLM extraction<br/>+ human review .-> Facts[(Verified plan facts)]
    end
    subgraph Agent[LangGraph agent]
        Q[Question] --> Router{LLM router}
        Router -->|policy question| Retrieve[Hybrid search + RRF<br/>+ cross-encoder rerank]
        Retrieve --> Grade[Grade chunks]
        Grade -->|none relevant, once| Rewrite[Rewrite query] --> Retrieve
        Grade --> Answer[Grounded answer<br/>with citations]
        Router -->|compare plans| Tool[lookup_plan_facts tool]
        Tool -->|all plans covered| Exact[Exact answer from facts]
        Tool -->|gaps| Fanout[Parallel per-plan retrieval] --> Answer
        Router -->|claim / complaint| Handover[interrupt: human handover]
        Router -->|greeting / vague / off-topic| Fixed[Fixed reply]
    end
    PG --> Retrieve
    PG --> Fanout
    Facts --> Tool
    Memory[(Checkpointer:<br/>conversation memory)] --- Agent
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · design decisions and the problems behind
them: [docs/ENGINEERING_DECISIONS.md](docs/ENGINEERING_DECISIONS.md).

## Measured results

| Metric | Value |
|---|---|
| Corpus | 4 insurers, policy wordings + brochures, ~240 pages, 640 chunks |
| Full ingestion (CPU, local embeddings) | ~85 s; re-runs skip unchanged documents |
| Plan comparison, verified facts (tool calling) | **~3.3 s**, ~880 tokens |
| Plan comparison, document retrieval across 4 plans | ~8 s |
| Parallel per-plan retrieval vs sequential | 3.9 s vs 7.3 s |
| Single-plan question (route, retrieve, grade, answer) | ~6 s |

## Tech stack

| Area | Tools |
|---|---|
| Agent orchestration | LangGraph (StateGraph, Send, interrupt, PostgreSQL checkpointer), LangChain core |
| LLMs | Provider-agnostic via config: Google Gemini (default), AWS Bedrock (Claude, Titan Embeddings) path implemented |
| Retrieval | PostgreSQL 17 + pgvector (HNSW), full-text search (tsvector, GIN), RRF, cross-encoder reranking |
| Embeddings / reranking | BAAI bge-small-en-v1.5 and ms-marco MiniLM via fastembed (ONNX, CPU) |
| Data | PyMuPDF, LangChain text splitters, psycopg 3, SQL migrations |
| Engineering | Python 3.13, uv, pydantic-settings, Docker Compose, pytest, ruff, pre-commit, gitleaks, GitHub Actions |

## Getting started

**Prerequisites:** Python 3.13, [uv](https://docs.astral.sh/uv/), Docker, a Gemini API key.

```bash
git clone https://github.com/aofficialhacker/insure-assist.git
cd insure-assist
cp .env.example .env          # set POSTGRES_PASSWORD (also inside DATABASE_URL) and GOOGLE_API_KEY
uv sync

docker compose up -d          # PostgreSQL 17 + pgvector, bound to localhost
uv run insure-assist-doctor   # checks config, database and AWS login
uv run insure-assist-migrate  # schema + conversation-memory tables
```

Add the policy PDFs listed in [data/SOURCES.md](data/SOURCES.md) to `data/raw/` (public documents,
downloaded from each insurer's website), then:

```bash
uv run insure-assist-ingest                      # PDFs -> chunks -> embeddings -> PostgreSQL
uv run insure-assist-agent "Is road ambulance covered under Care Supreme?"
uv run insure-assist-agent --chat                # conversation with memory
uv run insure-assist-agent --draw                # print the agent graph as Mermaid
```

| Command | Purpose |
|---|---|
| `insure-assist-search "q" --mode all [--plan care/care-supreme]` | Compare reranked, hybrid, vector and keyword retrieval |
| `insure-assist-ask "q"` | Plain RAG chain, without the agent |
| `insure-assist-facts extract \| review \| list \| set` | Build and verify the plan-facts table |

## Configuration

All settings are validated at startup (`src/insure_assist/config.py`); see `.env.example`.

| Setting | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `google` | `google` or `bedrock` |
| `EMBED_PROVIDER` | `local` | `local` (bge-small, 384-d) or `bedrock` (Titan V2, 1024-d) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1200 / 150 | Characters per chunk |
| `RERANK_CANDIDATES` / `TOP_K` | 20 / 5 | Hybrid candidates passed to the reranker / chunks kept |
| `LLM_REQUESTS_PER_MINUTE` / `LLM_BURST` | 12 / 4 | Client-side token-bucket rate limiting |

## Project structure

```text
src/insure_assist/
├── loading.py      # PDF parsing: reading order, cleaning, chunking
├── ingest.py       # idempotent, versioned ingestion
├── embeddings.py   # embedding providers behind LangChain's Embeddings interface
├── search.py       # vector, keyword, hybrid (RRF) and reranked retrieval
├── rerank.py       # cross-encoder reranking
├── answer.py       # grounded generation, citation checks, rate limiting
├── agent.py        # LangGraph graph: router, routes, loops, fan-out, handover
├── tools.py        # lookup_plan_facts tool (read-only SQL)
├── facts.py        # LLM fact extraction with quote checks + human review CLI
├── memory.py       # PostgreSQL checkpointer
├── handover.py     # contact validation, masking, handover requests
├── db.py           # connections and migrations
└── migrations/     # numbered SQL migrations
tests/              # unit tests (no network) + integration tests (DB, models)
```

## Testing

```bash
uv run pytest                    # 57 unit tests: logic, graph wiring, interrupt/resume cycle
uv run pytest -m integration     # 8 integration tests: real PostgreSQL, embedding and reranker models
```

CI runs on every push: dependency install from the lockfile, pre-commit (ruff lint + format, gitleaks
secret scan), and the unit test suite.

## Roadmap

- [x] Ingestion, hybrid retrieval and reranking
- [x] Grounded answers with citation validation
- [x] LangGraph agent: routing, parallel retrieval, grading loop, tool calling, memory, human handover
- [ ] FastAPI service with streaming responses and a production Docker image
- [ ] Evaluation suite: golden questions, retrieval recall@k, faithfulness, latency and cost
- [ ] AWS deployment with Terraform: ECS Fargate, RDS PostgreSQL, S3-triggered ingestion, Bedrock with Guardrails
- [ ] CI/CD to AWS with GitHub OIDC, CloudWatch observability

## Data and disclaimer

Only publicly available policy documents published by the insurers are used; they are not redistributed
here (see [data/SOURCES.md](data/SOURCES.md)). Answers are informational and are not insurance advice;
the policy schedule and the insurer's documents always prevail.

## License

[MIT](LICENSE)
