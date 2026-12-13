"""Embedding models behind LangChain's Embeddings interface, chosen by EMBED_PROVIDER.

Callers only ever use embed_documents() / embed_query(), so switching from the local stand-in
to Bedrock Titan is a config change (plus re-embedding), never a code change.

Try it:  uv run python -m insure_assist.embeddings
"""

from functools import lru_cache

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings

from insure_assist.config import Settings, get_settings


class LocalEmbeddings(Embeddings):
    """BAAI/bge-small-en-v1.5 running on CPU through fastembed (ONNX). No API, no cost.

    bge models are trained with an instruction prefix on queries only. fastembed's
    query_embed() adds it and passage_embed() does not, so the two must not be mixed up.
    """

    def __init__(self, model_name: str, cache_dir: str | None = None, batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.passage_embed(texts, batch_size=self.batch_size)
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def build_embeddings(s: Settings) -> Embeddings:
    if s.embed_provider == "bedrock":
        # Imported here so the local setup does not need AWS libraries loaded
        from langchain_aws import BedrockEmbeddings

        return BedrockEmbeddings(
            model_id=s.bedrock_embed_model_id,
            region_name=s.aws_region,
            credentials_profile_name=s.aws_profile,
            model_kwargs={"dimensions": s.embed_dimensions, "normalize": True},
        )
    return LocalEmbeddings(s.local_embed_model, cache_dir=s.model_cache_dir)


@lru_cache
def get_embeddings() -> Embeddings:
    """One shared model per process: loading it takes seconds, embedding takes milliseconds."""
    return build_embeddings(get_settings())


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
    return dot / norm


def main() -> None:
    s = get_settings()
    emb = get_embeddings()
    question = "Is maternity covered, and after how long?"
    passages = [
        "Maternity expenses are covered after a waiting period of 24 months from policy start.",
        "Room rent is limited to 1% of the sum insured per day.",
        "The policy can be renewed for life; renewal cannot be refused on grounds of claims.",
        "Pre-existing diseases are covered after 36 months of continuous coverage.",
    ]
    q = emb.embed_query(question)
    docs = emb.embed_documents(passages)
    print(f"model: {s.embed_provider}:{s.embed_model_name}   vector size: {len(q)}")
    print(f"\nquestion: {question}\n")
    for score, text in sorted(
        ((_cosine(q, d), p) for d, p in zip(docs, passages, strict=True)), reverse=True
    ):
        print(f"  {score:.3f}  {text}")


if __name__ == "__main__":
    main()
