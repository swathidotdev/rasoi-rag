"""Cross-encoder reranking.

Unlike the embedder, a cross-encoder reads the query and the recipe together,
which ranks better but is too slow to run on the whole collection.
"""
from functools import lru_cache

from config import RERANKER_MODEL  # import config before torch, see config.py

from sentence_transformers import CrossEncoder

from retrieval.embedder import pick_device


@lru_cache(maxsize=1)
def load_reranker() -> CrossEncoder:
    return CrossEncoder(RERANKER_MODEL, device=pick_device())


def rerank(query: str, candidates: list[dict], top_n: int = 5) -> list[dict]:
    """Return the `top_n` candidates by relevance, with 'rerank_score' added."""
    if not candidates:
        return []
    # The model reads a limited number of tokens, so send the start of each recipe.
    pairs = [(query, c["full_text"][:1000]) for c in candidates]
    scores = load_reranker().predict(pairs, show_progress_bar=False)
    scored = [{**c, "rerank_score": round(float(s), 4)} for c, s in zip(candidates, scores)]
    return sorted(scored, key=lambda c: c["rerank_score"], reverse=True)[:top_n]
