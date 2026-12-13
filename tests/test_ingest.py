"""Integration test for ingestion: real Postgres (docker compose) and the real local model.

Run with:  uv run pytest -m integration
It only touches rows for its own test file name and removes them afterwards.
"""

from collections.abc import Iterator
from pathlib import Path

import psycopg
import pymupdf
import pytest

from insure_assist.config import get_settings
from insure_assist.db import connect
from insure_assist.embeddings import get_embeddings
from insure_assist.ingest import ingest_file

pytestmark = pytest.mark.integration
TEST_FILE = "testco_test-plan_wording.pdf"


def make_pdf(path: Path, text: str) -> None:
    doc = pymupdf.open()
    for i in range(3):
        doc.new_page().insert_textbox(pymupdf.Rect(72, 72, 520, 760), f"{text} Page part {i}.")
    doc.save(path)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    with connect() as c:
        # Documents must belong to a catalog plan (foreign key), so register a test plan
        c.execute(
            "INSERT INTO plans (insurer, plan_name, insurer_display, plan_display)"
            " VALUES ('testco', 'test-plan', 'Test Co', 'Test Plan') ON CONFLICT DO NOTHING"
        )
        yield c
        c.execute("DELETE FROM documents WHERE file_name = %s", (TEST_FILE,))
        c.execute("DELETE FROM plans WHERE insurer = 'testco' AND plan_name = 'test-plan'")


def test_ingest_is_idempotent_and_replaces_changed_files(
    conn: psycopg.Connection, tmp_path: Path
) -> None:
    s, emb = get_settings(), get_embeddings()
    pdf = tmp_path / TEST_FILE

    make_pdf(pdf, "Maternity benefits are covered after a waiting period of 24 months.")
    first = ingest_file(conn, pdf, emb, s)
    assert first.status == "added"
    assert first.chunks >= 1

    again = ingest_file(conn, pdf, emb, s)
    assert again.status == "skipped"

    make_pdf(pdf, "Room rent is limited to one percent of the sum insured per day.")
    changed = ingest_file(conn, pdf, emb, s)
    assert changed.status == "replaced"

    rows = conn.execute(
        "SELECT count(*), bool_and(c.content LIKE 'Room rent%%')"
        " FROM chunks c JOIN documents d ON d.id = c.document_id WHERE d.file_name = %s",
        (TEST_FILE,),
    ).fetchone()
    assert rows == (changed.chunks, True)  # old chunks gone, only the new text remains
