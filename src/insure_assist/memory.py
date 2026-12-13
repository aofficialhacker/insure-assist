"""Conversation memory: LangGraph's Postgres checkpointer.

After every step, the agent's state for a conversation (a "thread") is saved to Postgres.
The next question on the same thread_id starts from that saved state, so follow-ups like
"and for HDFC?" can be understood, even after the process restarts.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row

from insure_assist.answer import AnswerResult
from insure_assist.config import get_settings
from insure_assist.search import Hit


def serializer() -> JsonPlusSerializer:
    """Only these classes of ours may be rebuilt from a checkpoint.

    Rebuilding arbitrary classes from stored data is how deserialization attacks work, so the
    checkpoint library refuses unknown types unless they are allowlisted.
    """
    return JsonPlusSerializer(allowed_msgpack_modules=[Hit, AnswerResult])


@contextmanager
def checkpointer() -> Iterator[PostgresSaver]:
    # Settings the Postgres saver requires: autocommit, dict rows, no prepared statements
    with psycopg.connect(
        get_settings().database_url.get_secret_value(),
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    ) as conn:
        yield PostgresSaver(conn, serde=serializer())


def setup() -> None:
    """Create the checkpoint tables (safe to run again). Called by insure-assist-migrate."""
    with checkpointer() as saver:
        saver.setup()
