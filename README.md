# AI Memory & Personalization Layer

![CI](https://github.com/Shubh2f90/AI-Personalized-Memory-Layer/actions/workflows/ci.yml/badge.svg)

A lightweight memory system that sits on top of an LLM and solves
a core problem with chatbots: **they forget everything between sessions.**

## Problem

Most LLM-based chatbots treat every conversation as if it's the first one.
Users have to repeat their context, preferences, skill level, and goals
every single time. This makes interactions feel disconnected and wastes
both the user's time and the system's tokens (since context has to be
re-explained instead of recalled).

## What this does

- Stores every conversation turn in a local database (SQLite for now).
- After every few turns, asks the LLM itself to extract durable facts
  about the user (preferences, goals, skill level, ongoing projects).
- Injects those facts into the system prompt of every future conversation
  — automatically, without the user repeating themselves.
- Over time, the assistant "knows" the user better instead of staying
  static from day one.

## Architecture

### System layers

```mermaid
flowchart TD
    U[User] --> M[main.py - interface]
    M --> E[chat_engine.py - logic]
    E <--> L[Groq LLM - gpt-oss-20b]
    E --> D[memory_db.py - storage]
    D <--> S[(SQLite - memory.db)]
```

### Message flow
```
User message
     │
     ▼
[ Save to messages table ]
     │
     ▼
[ Build system prompt from stored facts ]
     │
     ▼
[ Send to LLM with recent conversation history ]
     │
     ▼
[ Save assistant reply ]
     │
     ▼
[ Every N turns: extract new facts via LLM → store in facts table ]
```

## Tech Stack

- Python 3
- SQLite (local memory store — will move to PostgreSQL + pgvector
  for semantic retrieval in the next phase)
- Groq API (openai/gpt-oss-20b model)

## Setup

```bash
pip install -r requirements.txt
```

Set your Groq API key (copy `.env.example` for reference):

```bash
# macOS / Linux
export GROQ_API_KEY="your-key-here"
# Windows PowerShell
$env:GROQ_API_KEY="your-key-here"
```

Run the chatbot, talk to it, exit, run it again. It should remember you:

```bash
python main.py
```

## Commands

You control what the assistant remembers:

| Command | What it does |
| --- | --- |
| `/facts` | List stored facts with their ids |
| `/forget <id>` | Delete one fact |
| `/clear` | Delete all facts |
| `exit` | Save new facts and quit |

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

Tests use a temporary SQLite file and a fake LLM client, so they need no API key and no network. They cover storage, prompt building, failed or empty model replies, fact extraction with duplicate filtering, and the CLI commands.

## Design decisions

- **Why extract facts instead of replaying full history?** Facts are short and durable, so they cost few tokens and survive long gaps between sessions.
- **Why save messages only after a good reply?** A failed model call would otherwise leave a lone user message in history and confuse later context.
- **Why can the user delete facts?** The LLM can extract wrong or outdated facts, so memory has to be inspectable and correctable.

## Status

🚧 **In Progress** — this is the foundational version (Phase 1 of a
30-day build). Current version proves the core memory loop works.

**Done:** tests, CI, memory management commands (`/facts`, `/forget`, `/clear`).

**Planned next:**
- Migrate to PostgreSQL + pgvector for semantic similarity search
  (so it retrieves *relevant* memories, not just recent ones)
- Goal-tracking layer (distinguish casual facts from active goals)
- Confidence scoring (reinforce facts that prove useful, decay ones
  that get corrected)
- Simple web UI (Streamlit) instead of CLI
- Deploy on Azure

## Why this matters

This addresses three real, common failure points in conversational AI:
1. **Missing the real need** — generic answers instead of personalized ones
2. **No long-term context** — forgetting past preferences and corrections
3. **Poor adaptation** — not adjusting depth/style to the actual user

## Author

Shubham Sharma ([@Shubh2f90](https://github.com/Shubh2f90))
