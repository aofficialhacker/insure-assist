"""Unit tests for the agent's wiring and routing logic. No model or database is called."""

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Send

from insure_assist import agent
from insure_assist.agent import (
    MAX_REWRITES,
    after_facts,
    after_grade,
    after_router,
    build_graph,
    format_history,
    new_turn,
    per_turn,
)
from insure_assist.search import Hit


def test_per_turn_reducer_appends_and_resets() -> None:
    assert per_turn(["a"], ["b"]) == ["a", "b"]
    assert per_turn(None, ["b"]) == ["b"]
    assert per_turn(["a", "b"], None) == []  # None = start of a new turn


def test_new_turn_resets_per_turn_lists_and_adds_the_question() -> None:
    state = new_turn("and for HDFC?")
    assert state["question"] == "and for HDFC?"
    assert isinstance(state["messages"][0], HumanMessage)
    assert all(state[k] is None for k in ("tried_queries", "plan_hits", "llm_usage", "timings"))


def test_format_history_leaves_out_the_latest_question() -> None:
    messages = [
        HumanMessage("PED waiting period in Care Supreme?"),
        AIMessage("36 months [1]."),
        HumanMessage("and for HDFC?"),
    ]
    history = format_history(messages)
    assert history == "User: PED waiting period in Care Supreme?\nAssistant: 36 months [1]."
    assert format_history([HumanMessage("first question")]) == "(none)"


def test_graph_compiles_with_a_checkpointer() -> None:
    assert build_graph(InMemorySaver()).checkpointer is not None


def edges() -> set[tuple[str, str]]:
    return {(e.source, e.target) for e in build_graph().get_graph().edges}


def test_graph_has_every_node() -> None:
    nodes = set(build_graph().get_graph().nodes)
    expected = {
        "router",
        "retrieve",
        "retrieve_plan",
        "grade",
        "rewrite",
        "generate",
        "refuse",
        "greet",
        "clarify",
        "facts_lookup",
        "facts_answer",
    }
    assert expected <= nodes


def test_graph_edges_including_the_retry_loop() -> None:
    e = edges()
    assert {("router", "retrieve"), ("router", "facts_lookup"), ("router", "refuse")} <= e
    assert {("facts_lookup", "facts_answer"), ("facts_lookup", "retrieve_plan")} <= e
    assert {("retrieve", "grade"), ("grade", "generate"), ("grade", "rewrite")} <= e
    assert ("rewrite", "retrieve") in e  # the loop
    assert ("retrieve_plan", "generate") in e  # fan-in
    assert ("facts_answer", "__end__") in e


def test_compare_route_tries_the_facts_table_first() -> None:
    assert after_router({"question": "q", "route": "compare_plans"}) == "facts_lookup"


def row(plan_id: str, fact: str = "ped_waiting") -> dict:
    return {
        "plan_id": plan_id,
        "plan": plan_id,
        "value": "36 months",
        "document": "d",
        "page": 1,
        "fact": fact,
    }


def two_plans(monkeypatch) -> None:
    monkeypatch.setattr(agent, "get_plans", lambda: {"a/x": None, "b/y": None})


def test_facts_answer_when_every_plan_is_covered(monkeypatch) -> None:
    two_plans(monkeypatch)
    state = {"fact_keys": ["ped_waiting"], "fact_rows": [row("a/x"), row("b/y")]}
    assert after_facts(state) == "facts_answer"


def test_searches_only_the_plans_missing_a_fact(monkeypatch) -> None:
    two_plans(monkeypatch)
    state = {"fact_keys": ["ped_waiting"], "fact_rows": [row("a/x")], "search_query": "pe"}
    sends = after_facts(state)
    assert isinstance(sends, list)
    assert all(isinstance(s, Send) and s.node == "retrieve_plan" for s in sends)
    assert [s.arg["plan_id"] for s in sends] == ["b/y"]  # a/x is already verified


def test_several_facts_need_every_pair_covered(monkeypatch) -> None:
    two_plans(monkeypatch)
    rows = [row("a/x", "room_rent"), row("b/y", "room_rent"), row("a/x", "copay")]
    state = {"fact_keys": ["room_rent", "copay"], "fact_rows": rows, "search_query": "q"}
    assert [s.arg["plan_id"] for s in after_facts(state)] == ["b/y"]  # b/y lacks copay


def test_falls_back_to_search_when_no_tool_was_called() -> None:
    state = {"fact_keys": [], "fact_rows": [], "search_query": "pe", "plans": ["b/y"]}
    sends = after_facts(state)
    assert [s.arg["plan_id"] for s in sends] == ["b/y"]  # only the plans asked about


def test_verified_facts_become_labelled_sources() -> None:
    hits = agent.fact_sources([row("care/care-supreme")])
    assert hits[0].doc_type == "verified fact"
    assert hits[0].content.startswith("VERIFIED FACT - Pre-existing disease waiting period")


def test_other_routes() -> None:
    assert after_router({"question": "q", "route": "handover"}) == "handover"
    assert after_router({"question": "q", "route": "off_topic"}) == "refuse"
    assert after_router({"question": "q", "route": "greeting"}) == "greet"
    assert after_router({"question": "q", "route": "clarify"}) == "clarify"
    assert after_router({"question": "q", "route": "policy_question"}) == "retrieve"


def test_fixed_reply_routes_end_without_searching() -> None:
    e = edges()
    for node in ("refuse", "greet", "clarify"):
        assert (node, "__end__") in e
        assert not any(src == node and dst != "__end__" for src, dst in e)


def hit() -> Hit:
    return Hit(1, "care", "care-supreme", "wording", 3, "text", 1.0)


def test_grade_outcomes() -> None:
    assert after_grade({"hits": [hit()], "rewrites": 0}) == "generate"
    assert after_grade({"hits": [], "rewrites": 0}) == "rewrite"
    # The loop is bounded: after MAX_REWRITES retries it stops and answers "not found"
    assert after_grade({"hits": [], "rewrites": MAX_REWRITES}) == "generate"
