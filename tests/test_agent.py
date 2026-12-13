"""Unit tests for the agent's wiring and routing logic. No model or database is called."""

from langgraph.types import Send

from insure_assist import agent
from insure_assist.agent import MAX_REWRITES, after_grade, after_router, build_graph
from insure_assist.search import Hit


def edges() -> set[tuple[str, str]]:
    return {(e.source, e.target) for e in build_graph().get_graph().edges}


def test_graph_has_every_node() -> None:
    nodes = set(build_graph().get_graph().nodes)
    expected = {"router", "retrieve", "retrieve_plan", "grade", "rewrite", "generate", "refuse"}
    assert expected <= nodes


def test_graph_edges_including_the_retry_loop() -> None:
    e = edges()
    assert {("router", "retrieve"), ("router", "retrieve_plan"), ("router", "refuse")} <= e
    assert {("retrieve", "grade"), ("grade", "generate"), ("grade", "rewrite")} <= e
    assert ("rewrite", "retrieve") in e  # the loop
    assert ("retrieve_plan", "generate") in e  # fan-in


def test_compare_route_fans_out_one_task_per_plan(monkeypatch) -> None:
    monkeypatch.setattr(agent, "get_plans", lambda: {"a/x": None, "b/y": None})
    sends = after_router({"question": "q", "route": "compare_plans", "search_query": "pe"})
    assert isinstance(sends, list)
    assert all(isinstance(s, Send) and s.node == "retrieve_plan" for s in sends)
    assert [s.arg["plan_id"] for s in sends] == ["a/x", "b/y"]


def test_compare_route_uses_only_named_plans_when_given() -> None:
    state = {"question": "q", "route": "compare_plans", "search_query": "pe", "plans": ["b/y"]}
    sends = after_router(state)
    assert [s.arg["plan_id"] for s in sends] == ["b/y"]


def test_other_routes() -> None:
    assert after_router({"question": "q", "route": "off_topic"}) == "refuse"
    assert after_router({"question": "q", "route": "policy_question"}) == "retrieve"


def hit() -> Hit:
    return Hit(1, "care", "care-supreme", "wording", 3, "text", 1.0)


def test_grade_outcomes() -> None:
    assert after_grade({"hits": [hit()], "rewrites": 0}) == "generate"
    assert after_grade({"hits": [], "rewrites": 0}) == "rewrite"
    # The loop is bounded: after MAX_REWRITES retries it stops and answers "not found"
    assert after_grade({"hits": [], "rewrites": MAX_REWRITES}) == "generate"
