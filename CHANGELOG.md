# Changelog

## Unreleased
- Added `/facts`, `/forget <id>` and `/clear` CLI commands.
- Messages are now saved only after a successful model reply.
- Added `MEMORY_DB_PATH` to relocate the SQLite file.
- Added pytest suite (16 tests) with a fake LLM client and GitHub Actions CI.

## 0.1.0
- SQLite storage, Groq chat engine, LLM fact extraction, CLI.
