# AI Personalized Memory Layer

![CI](https://github.com/Shubh2f90/AI-Personalized-Memory-Layer/actions/workflows/ci.yml/badge.svg)

A per-user semantic memory service for LLM applications. Any chatbot can plug in via REST (`FastAPI`) or Python (`chat_engine`) to store durable facts about each user, retrieve only the most relevant memories per turn with `pgvector`, and inspect every extraction run in a `Streamlit` pipeline dashboard.

---

## Problem

Stateless LLM chatbots forget everything once a session ends or a message falls outside the recent context window:
- Users repeat their background, preferences, and goals every session.
- Dumping raw conversation logs or *all* known facts into every prompt wastes tokens and degrades answer quality as history grows.
- Naive "last N messages" context windows silently lose important facts stated 50+ turns ago.

This project solves that with a layered memory service: **per-user PostgreSQL + pgvector storage**, **semantic top-k fact injection**, and an **incremental, watermarked, Pydantic-validated extraction pipeline**.

---

## Architecture

```mermaid
flowchart TD
    CLI["main.py (CLI)"] --> Engine["chat_engine.py (Service & Prompt Logic)"]
    API["api.py (FastAPI REST)"] --> Engine
    UI["app.py (Streamlit Dashboard)"] --> Engine

    Engine --> Emb["embeddings.py (all-MiniLM-L6-v2, 384-d)"]
    Engine --> Ext["fact_extractor.py (Watermark + Pydantic)"]
    Engine --> DB["memory_db.py (All SQL / psycopg)"]
    Engine <--> LLM["Groq API (openai/gpt-oss-20b)"]

    Ext --> Emb
    Ext --> DB
    Backfill["backfill_embeddings.py"] --> Emb
    Backfill --> DB

    DB <--> PG[("PostgreSQL + pgvector (Neon)")]
```

**Strict layer boundary:**
- `main.py`, `api.py`, and `app.py` are thin interfaces with no SQL and no direct DB imports.
- `chat_engine.py` orchestrates retrieval, prompt construction, and LLM calls.
- `fact_extractor.py` owns incremental extraction, JSON parsing, and Pydantic quality checks.
- `memory_db.py` is the **only** module containing SQL.

---

## Data Model

All tables are created idempotently by `memory_db.init_db()` with foreign keys and indexes on `user_id` and `created_at`:

| Table | Purpose | Key Columns & Constraints |
| --- | --- | --- |
| `users` | Per-user isolation anchor | `id TEXT PRIMARY KEY`, `created_at TIMESTAMPTZ` |
| `messages` | Raw per-user conversation turns | `id BIGSERIAL PK`, `user_id FK -> users(id)`, `role`, `content`, `created_at` |
| `facts` | Durable extracted memories + vectors + confidence | `id BIGSERIAL PK`, `user_id FK`, `fact`, `normalized_fact`, `source_message_id FK -> messages(id)`, `confidence`, `reinforcement_count`, `is_active`, `embedding vector(384)`, `last_reinforced_at`, `UNIQUE (user_id, normalized_fact)`, HNSW cosine index |
| `goals` | Active/paused/completed user goals | `id BIGSERIAL PK`, `user_id FK`, `goal`, `normalized_goal`, `status`, `priority`, `confidence`, `embedding vector(384)`, `completed_at`, `UNIQUE (user_id, normalized_goal)`, HNSW cosine index |
| `extraction_watermarks` | Idempotent incremental cursor | `user_id PK/FK`, `last_processed_message_id BIGINT`, `updated_at` |
| `pipeline_runs` | Audit log for extraction jobs | `id BIGSERIAL PK`, `user_id FK`, `started_at`, `finished_at`, `rows_read`, `facts_written`, `facts_rejected`, `status`, `error` |

---

## Pipeline Flow

```mermaid
flowchart LR
    M["New user message"] --> E1["Embed message (all-MiniLM-L6-v2)"]
    E1 --> S["pgvector cosine + confidence search (top-k facts & goals)"]
    S --> P["Inject relevant facts & active goals into system prompt"]
    P --> L["Call openai/gpt-oss-20b (reasoning_effort=low)"]
    L -->|Non-empty reply| W["Persist user + assistant messages"]
    W --> WM["Read messages where id > last_processed_message_id"]
    WM --> J["LLM emits JSON facts, goals, confirmations & corrections"]
    J --> V["Pydantic + normalized dedup checks"]
    V -->|Valid fact / goal| SF["Embed & INSERT ON CONFLICT DO NOTHING"]
    V -->|Confirmed / Corrected| CF["Reinforce confidence or decay/archive below 0.15"]
    V -->|Invalid / Duplicate| RJ["Log & increment facts_rejected"]
    SF --> ADV["Advance watermark & write pipeline_runs row"]
```

1. **Idempotency**: Running extraction twice without new messages reads `0` rows, skips the LLM call, writes `0` facts, and logs a `noop` run. Failed runs never advance the watermark.
2. **Quality checks**: `fact_extractor.ExtractedFact` and `ExtractedGoal` reject empty strings, entries exceeding 200 characters, out-of-range confidence (`< 0` or `> 1`), and normalized duplicates (trimmed, space-collapsed, lowercased).
3. **Confidence scoring & contradiction decay**: Confirmed facts are reinforced (`+0.1` up to `1.0`), while corrected/outdated facts decay (`-0.3`) and are archived (`is_active = FALSE`) once confidence drops below `0.15`.

---

## Design Decisions and Trade-Offs

- **Dedicated `normalized_fact` column + `UNIQUE (user_id, normalized_fact)` vs. Python-only deduplication**: Enforces uniqueness at the database layer under concurrent API requests while preserving the user-facing casing in `fact`.
- **Incremental message watermark vs. sliding window re-extraction**: Reading `WHERE id > last_processed_message_id` prevents re-reading old turns and cuts LLM extraction cost, though it assumes facts can be inferred within each batch without re-scanning old context.
- **Per-item Pydantic validation vs. whole-batch failure**: Validating each candidate fact individually lets good facts succeed while bad/duplicate rows are logged and counted in `facts_rejected`.
- **HNSW index (`vector_cosine_ops`) vs. IVFFlat**: HNSW works cleanly even on empty or small tables without a separate training step, at the cost of slightly higher memory usage per vector.

---

## Why This Is Hard

### 1. The Reasoning-Model Empty-Reply Bug (`openai/gpt-oss-20b`)
`openai/gpt-oss-20b` is a reasoning model whose hidden chain-of-thought consumes tokens from `max_tokens`. With a tight token budget or high reasoning effort, the model can spend the entire budget thinking and return an **empty string** (`""`) as the visible reply.
- **Mitigation**: Every `openai/gpt-oss-20b` call sets `reasoning_effort="low"` and a generous `max_tokens` (`2000` for chat, `1200` for JSON extraction). Empty replies and API errors are explicitly caught, surfaced cleanly, and **never persisted** to `messages`, preventing dangling user turns from polluting future context.

### 2. Recency vs. Relevance
Chat history windows (`limit=9`) handle immediate turn-to-turn flow ("what did I just say?"), while long-term user attributes stated 50+ turns earlier fall out of recency completely. Conversely, injecting *every* stored fact into the system prompt does not scale.
- **Mitigation**: Long-term facts and active goals are stored separately, embedded with `all-MiniLM-L6-v2`, and selected per turn by cosine similarity + confidence (`top_k`), while short-term messages stay bounded to recent turns.

---

## Setup

### 1. Environment Variables
Copy `.env.example` to `.env` (never commit `.env`) or export in your shell:

```powershell
$env:GROQ_API_KEY="your-groq-api-key"
$env:DATABASE_URL="postgresql://user:pass@your-neon-host/dbname?sslmode=require"
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

*(Note: on CPU-only Linux/containers, install CPU PyTorch first: `pip install --index-url https://download.pytorch.org/whl/cpu torch`.)*

### 3. Backfill Existing Facts (if upgrading from Phase 1)

```bash
python backfill_embeddings.py
```

### 4. Run Any Interface

- **FastAPI REST service + Swagger UI (`/docs`)**:
  ```bash
  uvicorn api:app --reload --port 8000
  ```
  Endpoints: `POST /chat`, `GET /memory/{user_id}`, `POST /memory/{user_id}/facts/{fact_id}/reinforce`, `POST /memory/{user_id}/facts/{fact_id}/decay`, `DELETE /memory/{user_id}/facts/{fact_id}`, `DELETE /memory/{user_id}`, `GET/POST /goals/{user_id}`, `PATCH/DELETE /goals/{user_id}/{goal_id}`, `GET /health`, and interactive docs at `http://localhost:8000/docs`.

- **Streamlit Dashboard**:
  ```bash
  streamlit run app.py
  ```

- **CLI**:
  ```bash
  python main.py --user alice
  ```
  Commands: `/facts`, `/forget <id>`, `/clear`, `/goals`, `/goal <text>`, `/done <id>`, `/reinforce <id>`, `/decay <id>`, `/search <query>`, `exit`.

### 5. Run with Docker / Docker Compose

Start PostgreSQL + pgvector, the FastAPI service (`:8000`), and the Streamlit dashboard (`:8501`) together:

```bash
docker compose up --build
```

Or run the single image directly:

```bash
docker build -t ai-memory-layer .
docker run --rm -p 8000:8000 -e GROQ_API_KEY -e DATABASE_URL ai-memory-layer
```

To run the Streamlit dashboard from the same image:

```bash
docker run --rm -p 8501:8501 -e GROQ_API_KEY -e DATABASE_URL ai-memory-layer \
  streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
```

---

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

- All unit and API tests mock the Groq client and embeddings so they run offline with zero API calls.
- Live PostgreSQL + `pgvector` integration tests run automatically when `TEST_DATABASE_URL` is set (and run in GitHub Actions via a `pgvector/pgvector:pg16` service container on every push).

---

## Deployment

A Render Blueprint is included in `render.yaml` defining both `ai-memory-layer-api` (`uvicorn api:app`) and `ai-memory-layer-dashboard` (`streamlit run app.py`).

1. Connect the GitHub repository in Render (or deploy `app.py` to Streamlit Community Cloud + `api.py` to Render).
2. Configure `GROQ_API_KEY` and `DATABASE_URL` (Neon connection string with pgvector enabled) in the host's environment/secret settings—never commit secrets to the repo.

---

## Honest Limitations

- **No authentication / authorization on `user_id`**: Any caller supplying a `user_id` can read or delete that user's memory; a production multi-tenant deployment needs API keys or JWT verification before trusting `user_id`.
- **LLM-driven contradiction detection**: Confidence decay relies on the extraction LLM identifying contradicted facts in the current batch (`corrected_fact_ids`); subtle contradictions across much older unretrieved facts may still require manual `/decay` or `/forget` cleanup.
- **Synchronous extraction option**: Running extraction inline on `POST /chat` with `extract_facts=True` adds a second LLM round-trip to turn latency; high-throughput deployments should set `extract_facts=False` and run `fact_extractor.run_extraction_for_user` in a background worker/cron.
- **Embedding footprint & language scope**: `all-MiniLM-L6-v2` runs locally on CPU (adding ~250–400 MB RAM + cold-start load time on free-tier hosts) and is tuned primarily for English text.
- **No automated SQLite migration**: Pre-existing rows in an old local `memory.db` file are not automatically imported into PostgreSQL.
