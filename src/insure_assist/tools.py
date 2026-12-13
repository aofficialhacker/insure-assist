"""Tools the agent's LLM may call.

A tool is a normal Python function plus a schema (built from its type hints) and a description
(its docstring). The LLM only *asks* for a call with arguments; our code validates those
arguments against the schema and runs the function.
"""

from typing import Literal, get_args

from langchain_core.tools import tool

from insure_assist.db import connect
from insure_assist.facts import FACTS

FactKey = Literal[
    "room_rent",
    "ped_waiting",
    "specific_disease_waiting",
    "initial_waiting",
    "copay",
    "road_ambulance",
    "restoration",
    "maternity",
]
assert set(get_args(FactKey)) == set(FACTS), "FactKey must list exactly the keys in FACTS"  # noqa: S101

# Fixed, parameterised SQL: the model chooses values, never the query
_LOOKUP_SQL = """
SELECT f.insurer || '/' || f.plan_name           AS plan_id,
       p.insurer_display || ' ' || p.plan_display AS plan,
       f.value_text, f.source_document, f.source_page
FROM plan_facts f
JOIN plans p USING (insurer, plan_name)
WHERE f.status = 'verified'
  AND f.fact_key = %(fact)s
  AND (%(plans)s::text[] IS NULL OR f.insurer || '/' || f.plan_name = ANY(%(plans)s::text[]))
ORDER BY plan
"""


@tool
def lookup_plan_facts(fact: FactKey, plans: list[str] | None = None) -> list[dict]:
    """Look up VERIFIED facts about health insurance plans from a curated, human-checked table.

    Use it to compare plans on one of these facts:
    room_rent (room rent limit), ped_waiting (pre-existing disease waiting period),
    specific_disease_waiting (specified disease / procedure waiting period),
    initial_waiting (initial waiting period), copay (co-payment),
    road_ambulance (road ambulance cover), restoration (restoration of the sum insured),
    maternity (maternity cover).

    Args:
        fact: the fact to look up.
        plans: plan ids such as "care/care-supreme"; leave empty for all plans.
    """
    with connect(vectors=False) as conn, conn.transaction():
        # Least privilege: for this transaction only, act as a role that can just SELECT
        conn.execute("SET LOCAL ROLE facts_reader")
        rows = conn.execute(_LOOKUP_SQL, {"fact": fact, "plans": plans or None}).fetchall()
    return [
        {"plan_id": r[0], "plan": r[1], "value": r[2], "document": r[3], "page": r[4]} for r in rows
    ]
