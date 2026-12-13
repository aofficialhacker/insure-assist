"""Tests for the facts tool. The schema test is a unit test; the others need the database.

Run the database ones with:  uv run pytest -m integration
"""

import psycopg
import pytest

from insure_assist.db import connect
from insure_assist.tools import lookup_plan_facts


def test_tool_schema_only_allows_known_facts() -> None:
    schema = lookup_plan_facts.args_schema.model_json_schema()
    assert "room_rent" in str(schema["properties"]["fact"])
    with pytest.raises(ValueError):
        lookup_plan_facts.invoke({"fact": "claim_settlement_ratio"})


@pytest.mark.integration
def test_lookup_returns_verified_facts_with_sources() -> None:
    rows = lookup_plan_facts.invoke({"fact": "ped_waiting"})
    assert rows, "expected verified ped_waiting facts (run insure-assist-facts review first)"
    assert {"plan_id", "plan", "value", "document", "page"} <= set(rows[0])


@pytest.mark.integration
def test_lookup_can_be_limited_to_plans() -> None:
    rows = lookup_plan_facts.invoke({"fact": "ped_waiting", "plans": ["care/care-supreme"]})
    assert [r["plan_id"] for r in rows] == ["care/care-supreme"]


@pytest.mark.integration
def test_facts_reader_role_cannot_write() -> None:
    with connect(vectors=False) as conn, conn.transaction():
        conn.execute("SET LOCAL ROLE facts_reader")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("DELETE FROM plan_facts")
