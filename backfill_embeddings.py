"""
backfill_embeddings.py
One-time / idempotent backfill script to compute embeddings for existing facts
that were stored before semantic retrieval (embedding IS NULL).
"""

import argparse
from dotenv import load_dotenv
import embeddings
import memory_db as db

load_dotenv()


def backfill_missing_embeddings(user_id: str | None = None) -> dict[str, int]:
    """Compute and store embeddings for all facts missing an embedding vector."""
    missing = db.get_facts_missing_embeddings(user_id=user_id)
    if not missing:
        return {"scanned": 0, "updated": 0}

    vectors = embeddings.embed_texts([str(row["fact"]) for row in missing])
    updated = 0
    for row, vec in zip(missing, vectors):
        if db.update_fact_embedding(str(row["user_id"]), int(row["id"]), vec):
            updated += 1

    return {"scanned": len(missing), "updated": updated}


def main() -> None:
    """CLI entrypoint for backfilling fact embeddings."""
    parser = argparse.ArgumentParser(
        description="Backfill sentence-transformer embeddings for stored facts."
    )
    parser.add_argument(
        "--user",
        help="Optional user_id to backfill (defaults to all users).",
    )
    args = parser.parse_args()

    db.init_db()
    stats = backfill_missing_embeddings(user_id=args.user)
    print(
        f"Backfill complete: scanned {stats['scanned']} facts, "
        f"updated {stats['updated']} embeddings."
    )


if __name__ == "__main__":
    main()
