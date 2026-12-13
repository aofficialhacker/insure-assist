"""Database access: connections and schema migrations.

Migrations are plain numbered .sql files in insure_assist/migrations/. Each one runs exactly
once, in order, inside a transaction, and is recorded in schema_migrations.
"""

from importlib.resources import files

import psycopg
from pgvector.psycopg import register_vector

from insure_assist.config import get_settings

# Arbitrary constant: only one process at a time may run migrations (e.g. two ECS tasks starting)
_MIGRATION_LOCK_ID = 7_310_001


def connect(*, vectors: bool = True) -> psycopg.Connection:
    """Open a connection. vectors=True teaches psycopg to send/receive pgvector values.

    autocommit=True: each statement commits on its own unless it runs inside an explicit
    `with conn.transaction():` block, which then is a real, independent transaction.
    """
    conn = psycopg.connect(
        get_settings().database_url.get_secret_value(), connect_timeout=5, autocommit=True
    )
    if vectors:
        register_vector(conn)
        # With a WHERE filter (one plan), plain HNSW returns its nearest ~40 chunks *first* and
        # filters *after*, which can leave too few matches. Iterative scan keeps searching the
        # index until LIMIT is filled with rows that pass the filter (pgvector >= 0.8).
        conn.execute("SET hnsw.iterative_scan = relaxed_order")
    return conn


def pending_migrations(conn: psycopg.Connection) -> list[str]:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
    )
    applied = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
    all_files = sorted(f.name for f in files("insure_assist.migrations").iterdir())
    return [name for name in all_files if name.endswith(".sql") and name not in applied]


def migrate() -> list[str]:
    """Apply every pending migration. Returns the names applied."""
    applied: list[str] = []
    # vectors=False: the vector extension may not exist yet on a brand-new database
    with connect(vectors=False) as conn, conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK_ID,))
        for name in pending_migrations(conn):
            sql = files("insure_assist.migrations").joinpath(name).read_text("utf-8")
            conn.execute(sql)  # type: ignore[arg-type]  # trusted file shipped with the app
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (name,))
            applied.append(name)
    return applied


def main() -> None:
    """`uv run insure-assist-migrate`"""
    done = migrate()
    print(f"Applied: {', '.join(done)}" if done else "Database is up to date.")

    # The conversation-memory tables belong to LangGraph; it creates and upgrades them itself
    from insure_assist.memory import setup  # local import: memory depends on this module

    setup()
    print("Conversation memory tables are ready.")


if __name__ == "__main__":
    main()
