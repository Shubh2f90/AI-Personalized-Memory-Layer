# Changelog

## Unreleased
- Added **Confidence Scoring & Contradiction Decay**: `reinforce_fact` and `decay_fact` (archiving facts below `0.15`), confidence-weighted `pgvector` ranking, and automatic confirmation/correction tracking in `fact_extractor.py`.
- Added **Goal-Tracking Layer**: PostgreSQL `goals` table (`active`, `paused`, `completed` with priority and vector embeddings), prompt injection in `chat_engine.py`, REST endpoints (`/goals/{user_id}`), CLI commands (`/goals`, `/goal`, `/done`), and Streamlit UI tab.
- Added per-fact confidence & delete REST endpoints (`/memory/{user_id}/facts/{fact_id}/reinforce`, `/decay`, `DELETE`) and CLI commands (`/reinforce`, `/decay`, `/search`).
- Added `docker-compose.yml` for one-command local PostgreSQL+pgvector, FastAPI API, and Streamlit dashboard startup.

## 0.2.0
- Migrated storage from SQLite to PostgreSQL + `pgvector` with strict `user_id` isolation and HNSW cosine similarity search.
- Added `embeddings.py` (`all-MiniLM-L6-v2`, 384-d) and idempotent `backfill_embeddings.py`.
- Added incremental, watermarked, Pydantic-validated extraction pipeline (`fact_extractor.py`) with `extraction_watermarks` and `pipeline_runs` audit logging.
- Added FastAPI REST API (`api.py`), Streamlit dashboard (`app.py`), `Dockerfile`, `render.yaml`, and GitHub Actions CI with `pgvector/pgvector:pg16`.

## 0.1.0
- SQLite storage, Groq chat engine, LLM fact extraction, CLI (`/facts`, `/forget`, `/clear`).
