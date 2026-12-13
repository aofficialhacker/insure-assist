"""The plans catalog: ids the code uses ("care/care-supreme") and names people use."""

from dataclasses import dataclass
from functools import lru_cache

from insure_assist.db import connect


@dataclass(frozen=True)
class Plan:
    insurer: str
    plan_name: str
    insurer_display: str
    plan_display: str

    @property
    def plan_id(self) -> str:
        return f"{self.insurer}/{self.plan_name}"

    @property
    def display(self) -> str:
        return f"{self.insurer_display} {self.plan_display}"


@lru_cache
def get_plans() -> dict[str, Plan]:
    """plan_id -> Plan, for every plan that has at least one ingested document."""
    with connect(vectors=False) as conn:
        rows = conn.execute(
            "SELECT p.insurer, p.plan_name, p.insurer_display, p.plan_display FROM plans p"
            " WHERE EXISTS (SELECT 1 FROM documents d"
            "  WHERE d.insurer = p.insurer AND d.plan_name = p.plan_name)"
            " ORDER BY p.insurer_display"
        ).fetchall()
    return {(p := Plan(*row)).plan_id: p for row in rows}


def display_name(insurer: str, plan_name: str) -> str:
    plan = get_plans().get(f"{insurer}/{plan_name}")
    return plan.display if plan else f"{insurer} {plan_name}"


def catalog_text() -> str:
    """One line per plan, for prompts: lets the model name plans it has no evidence for."""
    return "\n".join(f"- {p.plan_id}: {p.display}" for p in get_plans().values())
