"""Retrieval over the chunks table.

    uv run insure-assist-search "ambulance charges covered"              # reranked (default)
    uv run insure-assist-search "room rent" --mode all                   # compare all four
    uv run insure-assist-search "room rent" --mode keyword --k 3

vector   : meaning-based, pgvector cosine distance on the HNSW index
keyword  : word-based, Postgres full-text search (stemmed English, ranked by ts_rank_cd)
hybrid   : both lists fused with Reciprocal Rank Fusion (RRF)
reranked : hybrid top RERANK_CANDIDATES, reordered by a cross-encoder, best TOP_K kept
"""

import argparse
from dataclasses import dataclass

import psycopg
from pgvector import Vector

from insure_assist.config import get_settings
from insure_assist.db import connect
from insure_assist.embeddings import get_embeddings
from insure_assist.rerank import get_reranker

# Keyword query: every word must appear (AND). Tried OR first: Postgres ts_rank has no IDF, so
# common words ("covered", "surgery") flooded the keyword list with noise and pushed the real
# cataract clauses out of the hybrid top 5. AND keeps keyword votes precise; vector search
# supplies the recall.
_KEYWORD_QUERY = "websearch_to_tsquery('english', %(text)s)"

_SELECT = (
    "SELECT c.id, d.insurer, d.plan_name, d.doc_type, c.page, c.content, {score} AS score"
    " FROM chunks c JOIN documents d ON d.id = c.document_id"
)

RRF_K = 60  # standard constant from the RRF paper: dampens the gap between rank 1 and rank 2
CANDIDATES = 40  # how deep each list goes before fusing


@dataclass
class Hit:
    chunk_id: int
    insurer: str
    plan_name: str
    doc_type: str
    page: int
    content: str
    score: float
    vector_rank: int | None = None  # filled by hybrid search: where each method ranked it
    keyword_rank: int | None = None
    hybrid_rank: int | None = None  # filled by reranked search: position before reranking

    @property
    def citation(self) -> str:
        return f"{self.insurer}/{self.plan_name} {self.doc_type} p.{self.page}"


def _query_vector(question: str) -> Vector:
    return Vector(get_embeddings().embed_query(question))


def vector_search(conn: psycopg.Connection, question: str, k: int = 5) -> list[Hit]:
    rows = conn.execute(
        _SELECT.format(score="1 - (c.embedding <=> %(q)s)")
        # Only compare against vectors from the same model as the query
        + " WHERE c.embedding_model = %(model)s"
        " ORDER BY c.embedding <=> %(q)s LIMIT %(k)s",
        {"q": _query_vector(question), "model": get_settings().embed_model_name, "k": k},
    ).fetchall()
    return [Hit(*row) for row in rows]


def keyword_search(conn: psycopg.Connection, question: str, k: int = 5) -> list[Hit]:
    rows = conn.execute(
        _SELECT.format(score="ts_rank_cd(c.tsv, q)") + f", {_KEYWORD_QUERY} q"
        " WHERE c.tsv @@ q ORDER BY score DESC LIMIT %(k)s",
        {"text": question, "k": k},
    ).fetchall()
    return [Hit(*row) for row in rows]


# Only our own constant is interpolated here; user text always goes in as a bound parameter.
_HYBRID_SQL = f"""
WITH scope AS (
    -- Documents in scope: all of them, or only the plans asked for ("care/care-supreme", ...)
    SELECT id FROM documents
    WHERE %(plans)s::text[] IS NULL OR insurer || '/' || plan_name = ANY(%(plans)s::text[])
),
vec AS (
    -- Inner ORDER BY ... LIMIT uses the HNSW index; ranks are numbered afterwards
    SELECT id, row_number() OVER (ORDER BY dist) AS rnk
    FROM (
        SELECT c.id, c.embedding <=> %(q)s AS dist
        FROM chunks c
        WHERE c.embedding_model = %(model)s AND c.document_id IN (SELECT id FROM scope)
        ORDER BY c.embedding <=> %(q)s
        LIMIT %(n)s
    ) t
),
kw AS (
    SELECT id, row_number() OVER (ORDER BY rank DESC) AS rnk
    FROM (
        SELECT c.id, ts_rank_cd(c.tsv, q) AS rank
        FROM chunks c, {_KEYWORD_QUERY} q
        WHERE c.tsv @@ q AND c.document_id IN (SELECT id FROM scope)
        ORDER BY rank DESC
        LIMIT %(n)s
    ) t
),
fused AS (
    SELECT coalesce(vec.id, kw.id) AS id,
           coalesce(1.0 / (%(rrf_k)s + vec.rnk), 0)
         + coalesce(1.0 / (%(rrf_k)s + kw.rnk), 0) AS score,
           vec.rnk AS vector_rank,
           kw.rnk  AS keyword_rank
    FROM vec FULL OUTER JOIN kw ON vec.id = kw.id
)
SELECT c.id, d.insurer, d.plan_name, d.doc_type, c.page, c.content,
       f.score, f.vector_rank, f.keyword_rank
FROM fused f
JOIN chunks c ON c.id = f.id
JOIN documents d ON d.id = c.document_id
ORDER BY f.score DESC
LIMIT %(k)s
"""  # noqa: S608


def hybrid_search(
    conn: psycopg.Connection, question: str, k: int = 5, plans: list[str] | None = None
) -> list[Hit]:
    """plans: optional plan ids ("care/care-supreme") to search within; None = all plans."""
    rows = conn.execute(
        _HYBRID_SQL,  # type: ignore[arg-type]  # constant SQL; user text only goes in as params
        {
            "q": _query_vector(question),
            "model": get_settings().embed_model_name,
            "text": question,
            "plans": plans,
            "n": CANDIDATES,
            "rrf_k": RRF_K,
            "k": k,
        },
    ).fetchall()
    return [Hit(*row) for row in rows]


def reranked_search(
    conn: psycopg.Connection, question: str, k: int = 5, plans: list[str] | None = None
) -> list[Hit]:
    """Hybrid search for a wide candidate set, then a cross-encoder picks the best k."""
    candidates = hybrid_search(conn, question, get_settings().rerank_candidates, plans)
    if not candidates:
        return []
    scores = get_reranker().score(question, [h.content for h in candidates])
    for position, (hit, score) in enumerate(zip(candidates, scores, strict=True), start=1):
        hit.hybrid_rank = position
        hit.score = score
    return sorted(candidates, key=lambda h: h.score, reverse=True)[:k]


def snippet(content: str, question: str, width: int = 220) -> str:
    """The part of a chunk around the first question word it contains (for human review)."""
    text = " ".join(content.split())
    lower = text.lower()
    words = sorted((w.strip("?.,'\"").lower() for w in question.split()), key=len, reverse=True)
    positions = [lower.find(w) for w in words if len(w) > 3 and w in lower]
    start = max(0, positions[0] - width // 3) if positions else 0
    prefix = "..." if start else ""
    return f"{prefix}{text[start : start + width]}..."


SEARCHES = {
    "reranked": reranked_search,
    "hybrid": hybrid_search,
    "vector": vector_search,
    "keyword": keyword_search,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the policy chunks")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=[*SEARCHES, "all"], default="reranked")
    parser.add_argument("--k", type=int, default=get_settings().top_k)
    parser.add_argument(
        "--plan", action="append", help="limit to a plan id, e.g. care/care-supreme (repeatable)"
    )
    args = parser.parse_args()

    with connect() as conn:
        modes = list(SEARCHES) if args.mode == "all" else [args.mode]
        for mode in modes:
            if mode in ("reranked", "hybrid"):
                hits = SEARCHES[mode](conn, args.question, args.k, args.plan)
            else:
                hits = SEARCHES[mode](conn, args.question, args.k)
            scope = f" in {args.plan}" if args.plan and mode in ("reranked", "hybrid") else ""
            print(f"\n=== {mode} search{scope}: {args.question!r}  ({len(hits)} hits)")
            for i, h in enumerate(hits, 1):
                ranks = ""
                if mode == "hybrid":
                    ranks = f"  (vector #{h.vector_rank or '-'}, keyword #{h.keyword_rank or '-'})"
                elif mode == "reranked":
                    ranks = f"  (was hybrid #{h.hybrid_rank})"
                print(f"{i}. [{h.score:.4f}] {h.citation}{ranks}")
                print(f"   {snippet(h.content, args.question)}")


if __name__ == "__main__":
    main()
