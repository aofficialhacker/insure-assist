"""Unit tests for the agent's wiring. Building the graph calls no model and no database."""

from insure_assist.agent import build_graph, pick_route


def test_graph_has_every_node() -> None:
    nodes = set(build_graph().get_graph().nodes)
    assert {"router", "retrieve", "retrieve_per_plan", "generate", "refuse"} <= nodes


def test_routes_lead_to_the_right_nodes() -> None:
    edges = {(e.source, e.target) for e in build_graph().get_graph().edges}
    assert ("router", "retrieve") in edges
    assert ("router", "retrieve_per_plan") in edges
    assert ("router", "refuse") in edges
    assert ("retrieve", "generate") in edges
    assert ("retrieve_per_plan", "generate") in edges
    assert ("refuse", "__end__") in edges


def test_pick_route_reads_the_router_decision() -> None:
    assert pick_route({"question": "q", "route": "compare_plans"}) == "compare_plans"
