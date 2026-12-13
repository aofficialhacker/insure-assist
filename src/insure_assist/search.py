"""Retrieval over the chunks table.

    uv run insure-assist-search "waiting period for maternity"
    uv run insure-assist-search "room rent" --mode keyword --k 3

vector  : meaning-based, pgvector cosine distance on the HNSW index
keyword : word-based, Postgres full-text search (stemmed English, ranked by ts_rank_cd)
Phase 2 merges both into hybrid search.
"""

import argparse
from dataclasses import dataclass

import psycopg
from pgvector import Vector

from insure_assist.config import get_settings
from insure_assist.db import connect
from insure_assist.embeddings import get_embeddings

_SELECT = (
    "SELECT c.id, d.insurer, d.plan_name, d.doc_type, c.page, c.content, {score} AS score"
    " FROM chunks c JOIN documents d ON d.id = c.document_id"
)


@dataclass
class Hit:
    chunk_id: int
    insurer: str
    plan_name: str
    doc_type: str
    page: int
    content: str
    score: float

    @property
    def citation(self) -> str:
        return f"{self.insurer}/{self.plan_name} {self.doc_type} p.{self.page}"


def vector_search(conn: psycopg.Connection, question: str, k: int = 5) -> list[Hit]:
    s = get_settings()
    query_vec = Vector(get_embeddings().embed_query(question))
    rows = conn.execute(
        _SELECT.format(score="1 - (c.embedding <=> %(q)s)")
        # Only compare against vectors from the same model as the query
        + " WHERE c.embedding_model = %(model)s"
        " ORDER BY c.embedding <=> %(q)s LIMIT %(k)s",
        {"q": query_vec, "model": s.embed_model_name, "k": k},
    ).fetchall()
    return [Hit(*row) for row in rows]


def keyword_search(conn: psycopg.Connection, question: str, k: int = 5) -> list[Hit]:
    rows = conn.execute(
        _SELECT.format(score="ts_rank_cd(c.tsv, q)")
        + ", websearch_to_tsquery('english', %(text)s) q"
        " WHERE c.tsv @@ q ORDER BY score DESC LIMIT %(k)s",
        {"text": question, "k": k},
    ).fetchall()
    return [Hit(*row) for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the policy chunks")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=["vector", "keyword", "both"], default="both")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    with connect() as conn:
        modes = ["vector", "keyword"] if args.mode == "both" else [args.mode]
        for mode in modes:
            search = vector_search if mode == "vector" else keyword_search
            hits = search(conn, args.question, args.k)
            print(f"\n=== {mode} search: {args.question!r}  ({len(hits)} hits)")
            for i, h in enumerate(hits, 1):
                preview = h.content[:160].replace("\n", " ")
                print(f"{i}. [{h.score:.3f}] {h.citation}\n   {preview}...")


if __name__ == "__main__":
    main()
