"""Ingest policy PDFs into Postgres: documents + chunks with embeddings.

    uv run insure-assist-ingest                 # every PDF in data/raw
    uv run insure-assist-ingest path/to/x.pdf   # specific files
    uv run insure-assist-ingest --force         # re-embed even unchanged files

Safe to re-run. Per file:
  unchanged (same SHA-256, same embedding model) -> skipped
  new                                            -> added
  changed file or different embedding model      -> old rows replaced
Each file is written in one transaction: a crash never leaves half a document in the database.
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import psycopg
from langchain_core.embeddings import Embeddings
from pgvector import Vector

from insure_assist.config import Settings, get_settings
from insure_assist.db import connect
from insure_assist.embeddings import get_embeddings
from insure_assist.loading import (
    PIPELINE_VERSION,
    file_sha256,
    load_pdf,
    parse_file_name,
    split_documents,
)


@dataclass
class IngestResult:
    file_name: str
    status: str  # "skipped" | "added" | "replaced"
    chunks: int = 0
    seconds: float = 0.0


def _is_current(
    conn: psycopg.Connection,
    doc_id: int,
    sha256: str,
    stored_sha: str,
    stored_pipeline: int,
    model: str,
) -> bool:
    """True when the file, the processing code and the embedding model are all unchanged."""
    if sha256 != stored_sha or stored_pipeline != PIPELINE_VERSION:
        return False
    row = conn.execute(
        "SELECT count(*) > 0 AND bool_and(embedding_model = %s) FROM chunks WHERE document_id = %s",
        (model, doc_id),
    ).fetchone()
    return bool(row and row[0])


def ingest_file(
    conn: psycopg.Connection, path: Path, emb: Embeddings, s: Settings, *, force: bool = False
) -> IngestResult:
    started = time.perf_counter()
    info = parse_file_name(path.name)  # reject badly named files before any work
    sha256 = file_sha256(path)
    model = s.embed_model_name

    existing = conn.execute(
        "SELECT id, sha256, pipeline_version FROM documents WHERE file_name = %s", (path.name,)
    ).fetchone()
    if (
        existing
        and not force
        and _is_current(conn, existing[0], sha256, existing[1], existing[2], model)
    ):
        return IngestResult(path.name, "skipped")

    pages = load_pdf(path)
    chunks = split_documents(pages, s.chunk_size, s.chunk_overlap)
    # Embedding is the slow part: do it before opening the write transaction
    vectors = emb.embed_documents([c.page_content for c in chunks])

    with conn.transaction():
        if existing:
            conn.execute("DELETE FROM documents WHERE id = %s", (existing[0],))  # cascades
        doc_row = conn.execute(
            "INSERT INTO documents (file_name, sha256, insurer, plan_name, doc_type, page_count,"
            " pipeline_version) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (
                path.name,
                sha256,
                info.insurer,
                info.plan_name,
                info.doc_type,
                len(pages),
                PIPELINE_VERSION,
            ),
        ).fetchone()
        assert doc_row is not None  # noqa: S101  # RETURNING always yields a row
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks"
                " (document_id, chunk_index, page, content, embedding_model, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                [
                    (
                        doc_row[0],
                        c.metadata["chunk_index"],
                        c.metadata["page"],
                        c.page_content,
                        model,
                        Vector(v),
                    )
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )

    status = "replaced" if existing else "added"
    return IngestResult(path.name, status, len(chunks), time.perf_counter() - started)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest policy PDFs into Postgres")
    parser.add_argument("pdfs", nargs="*", type=Path, help="default: every PDF in data/raw")
    parser.add_argument("--force", action="store_true", help="re-embed even unchanged files")
    args = parser.parse_args()

    s = get_settings()
    paths = args.pdfs or sorted(Path("data/raw").glob("*.pdf"))
    if not paths:
        raise SystemExit("No PDFs found in data/raw")

    print(f"Embedding model: {s.embed_provider}:{s.embed_model_name}")
    emb = get_embeddings()
    with connect() as conn:
        for path in paths:
            r = ingest_file(conn, path, emb, s, force=args.force)
            detail = f"{r.chunks:4d} chunks in {r.seconds:5.1f}s" if r.status != "skipped" else ""
            print(f"  {r.status:<9} {r.file_name:<42} {detail}")
        totals = conn.execute("SELECT count(DISTINCT document_id), count(*) FROM chunks").fetchone()
    if totals:
        print(f"Database now holds {totals[0]} documents, {totals[1]} chunks.")


if __name__ == "__main__":
    main()
