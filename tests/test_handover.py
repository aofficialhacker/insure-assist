"""Handover: contact checks, and the full interrupt -> resume cycle through the real graph.

The router (an LLM call) and the database write are replaced by stubs, so this runs anywhere.
"""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from insure_assist import agent
from insure_assist.agent import HANDOVER_ASK, HANDOVER_RETRY, build_graph, new_turn
from insure_assist.handover import mask_contact, normalize_contact
from insure_assist.memory import serializer


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("98765 43210", "9876543210"),
        ("+91-98765-43210", "+919876543210"),
        ("Vishal@Example.com", "vishal@example.com"),
        ("12345", None),  # too short
        ("1234567890", None),  # Indian mobiles start with 6-9
        ("call me", None),
    ],
)
def test_normalize_contact(raw: str, clean: str | None) -> None:
    assert normalize_contact(raw) == clean


def test_mask_contact_hides_most_of_it() -> None:
    assert mask_contact("9876543210") == "******3210"
    assert mask_contact("vishal@example.com") == "v***@example.com"


@pytest.fixture
def graph_and_requests(monkeypatch):
    def fake_router(state):
        return {
            "route": "handover",
            "standalone_question": state["question"],
            "plans": [],
            "search_query": state["question"],
        }

    created: list[tuple[str, str, str]] = []

    def fake_create_request(thread_id: str, question: str, contact: str) -> int:
        created.append((thread_id, question, contact))
        return 42

    monkeypatch.setattr(agent, "router", fake_router)
    monkeypatch.setattr(agent, "create_request", fake_create_request)
    return build_graph(InMemorySaver(serde=serializer())), created


def test_handover_pauses_retries_and_resumes(graph_and_requests) -> None:
    graph, created = graph_and_requests
    config = {"configurable": {"thread_id": "t1"}}

    state = graph.invoke(new_turn("I want to file a claim"), config)
    assert state["__interrupt__"][0].value["message"] == HANDOVER_ASK  # paused, asking
    assert created == []  # nothing written before a valid contact

    state = graph.invoke(Command(resume="call me maybe"), config)
    assert state["__interrupt__"][0].value["message"] == HANDOVER_RETRY  # asked again

    state = graph.invoke(Command(resume="98765 43210"), config)
    assert "__interrupt__" not in state
    assert "Request #42" in state["result"].answer
    assert "******3210" in state["result"].answer  # masked on screen
    assert created == [("t1", "I want to file a claim", "9876543210")]  # written exactly once


def test_handover_gives_up_after_three_bad_replies(graph_and_requests) -> None:
    graph, created = graph_and_requests
    config = {"configurable": {"thread_id": "t2"}}
    graph.invoke(new_turn("talk to an agent"), config)
    for _ in range(3):
        state = graph.invoke(Command(resume="no"), config)
    assert "no request was created" in state["result"].answer
    assert created == []
