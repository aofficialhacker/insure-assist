"""The InsureAssist agent, built with LangGraph.

    uv run insure-assist-agent "What is the pre-existing disease waiting period in each plan?"
    uv run insure-assist-agent --draw          # print the graph as a Mermaid diagram

START -> router --policy_question--> retrieve ----------> generate -> END
                --compare_plans----> retrieve_per_plan -> generate
                --off_topic--------> refuse -> END

The router is an LLM call with structured output: it decides the route and which plans the
question names. Plain code then picks the path, so each step can be tested and traced.
"""

import argparse
import time
from typing import Literal, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from insure_assist.answer import (
    USD_TO_INR,
    AnswerResult,
    build_chat_model,
    generate_answer,
    token_cost,
)
from insure_assist.catalog import catalog_text, get_plans
from insure_assist.config import get_settings
from insure_assist.db import connect
from insure_assist.search import Hit, reranked_search

Route = Literal["policy_question", "compare_plans", "off_topic"]
PER_PLAN_K = 3  # chunks kept from each plan when comparing plans

OFF_TOPIC = (
    "I can only answer questions about the health insurance policies in my library: "
    "coverage, exclusions, waiting periods, limits and claims."
)

ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You route questions for an assistant that answers from health insurance policy
documents. The plans in the library are:
{catalog}

Choose route:
- policy_question: about coverage, exclusions, waiting periods, limits, definitions, renewals
  or claims, for one plan, a few named plans, or no particular plan.
- compare_plans: asks to compare plans, or asks about "each plan", "all plans", or "which plan".
- off_topic: not about these health insurance policies.

plans: the ids (exactly as listed above) of every plan the question names, by insurer or plan
name. Leave it empty when no plan is named.

search_query: the question as a short search query of its key terms, WITHOUT insurer or plan
names (policy documents rarely repeat their own brand name, so those words only hurt search).
Example: "Is cataract surgery covered under Niva Bupa ReAssure?" -> "cataract surgery cover".""",
        ),
        ("human", "{question}"),
    ]
)


class RouteDecision(BaseModel):
    route: Route
    plans: list[str] = Field(default_factory=list, description="plan ids named in the question")
    search_query: str = Field(default="", description="key terms only, no insurer/plan names")


class AgentState(TypedDict, total=False):
    question: str
    route: Route
    plans: list[str]  # plan ids to search within; empty = all plans
    search_query: str  # what retrieval searches for; the answer step still sees the question
    hits: list[Hit]
    result: AnswerResult
    router_tokens: tuple[int, int, float]  # input tokens, output tokens, USD
    retrieval_ms: int


# ---------- nodes: each takes the state and returns only the keys it changes ----------


def router(state: AgentState) -> AgentState:
    s = get_settings()
    chain = ROUTER_PROMPT | build_chat_model(s).with_structured_output(
        RouteDecision, include_raw=True
    )
    out = chain.invoke({"catalog": catalog_text(), "question": state["question"]})
    decision: RouteDecision | None = out["parsed"]
    if decision is None:  # unparseable: fall back to the safest useful path
        decision = RouteDecision(route="policy_question")
    known = get_plans()
    plans = [p for p in decision.plans if p in known]  # never trust ids the model invents
    usage = getattr(out["raw"], "usage_metadata", None) or {}
    return {
        "route": decision.route,
        "plans": plans,
        "search_query": decision.search_query.strip() or state["question"],
        "router_tokens": token_cost(usage, s),
    }


def retrieve(state: AgentState) -> AgentState:
    started = time.perf_counter()
    with connect() as conn:
        hits = reranked_search(
            conn, state["search_query"], get_settings().top_k, state.get("plans") or None
        )
    return {"hits": hits, "retrieval_ms": int((time.perf_counter() - started) * 1000)}


def retrieve_per_plan(state: AgentState) -> AgentState:
    """One filtered search per plan, so every plan gets a fair share of the sources."""
    started = time.perf_counter()
    plan_ids = state.get("plans") or list(get_plans())
    hits: list[Hit] = []
    with connect() as conn:
        for plan_id in plan_ids:
            hits += reranked_search(conn, state["search_query"], PER_PLAN_K, [plan_id])
    return {"hits": hits, "retrieval_ms": int((time.perf_counter() - started) * 1000)}


def generate(state: AgentState) -> AgentState:
    compare = state.get("route") == "compare_plans"
    return {"result": generate_answer(state["question"], state.get("hits", []), compare=compare)}


def refuse(state: AgentState) -> AgentState:
    return {"result": AnswerResult(state["question"], OFF_TOPIC, found=False)}


def pick_route(state: AgentState) -> str:
    return state["route"]


# ---------- the graph ----------


def build_graph():  # noqa: ANN201  # a compiled LangGraph graph
    graph = StateGraph(AgentState)
    graph.add_node("router", router)
    graph.add_node("retrieve", retrieve)
    graph.add_node("retrieve_per_plan", retrieve_per_plan)
    graph.add_node("generate", generate)
    graph.add_node("refuse", refuse)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        pick_route,
        {
            "policy_question": "retrieve",
            "compare_plans": "retrieve_per_plan",
            "off_topic": "refuse",
        },
    )
    graph.add_edge("retrieve", "generate")
    graph.add_edge("retrieve_per_plan", "generate")
    graph.add_edge("generate", END)
    graph.add_edge("refuse", END)
    return graph.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the InsureAssist agent")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--draw", action="store_true", help="print the graph as Mermaid")
    args = parser.parse_args()
    graph = build_graph()

    if args.draw:
        print(graph.get_graph().draw_mermaid())
        return
    if not args.question:
        parser.error("a question is required (or use --draw)")

    started = time.perf_counter()
    state = graph.invoke({"question": args.question})
    total_ms = int((time.perf_counter() - started) * 1000)
    r: AnswerResult = state["result"]
    plans = get_plans()

    print(f"\nQ: {args.question}")
    print(f"route: {state['route']}   plans: {state.get('plans') or 'all'}")
    if state["route"] != "off_topic":
        print(f"search query: {state.get('search_query')!r}")
    print(f"\nA: {r.answer}\n")
    if r.sources:
        print("Sources:")
        for n, h in r.sources.items():
            name = plans[f"{h.insurer}/{h.plan_name}"].display
            print(f"  [{n}] {name}, {h.doc_type} p.{h.page}")
    for w in r.warnings:
        print(f"  WARNING: {w}")

    router_in, router_out, router_cost = state.get("router_tokens", (0, 0, 0.0))
    cost = router_cost + r.cost_usd
    print(
        f"\ntotal {total_ms} ms (retrieval {state.get('retrieval_ms', 0)} ms, answer LLM "
        f"{r.llm_ms} ms) | tokens: router {router_in}+{router_out}, answer "
        f"{r.input_tokens}+{r.output_tokens} | cost ${cost:.5f} (~Rs {cost * USD_TO_INR:.3f})"
    )


if __name__ == "__main__":
    main()
