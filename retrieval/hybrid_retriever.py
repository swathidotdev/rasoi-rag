"""Hybrid recipe search.

BM25 and vector results are merged with Reciprocal Rank Fusion, filtered by
exclusions and diet, then reranked by a cross-encoder.
"""
import logging
import os
from dataclasses import dataclass

from config import (
    BM25_CANDIDATES, BM25_INDEX_PATH, CHROMA_DB_PATH, DATAFRAME_PATH, DENSE_CANDIDATES,
    RERANK_TOP_N, RRF_K, TOP_K, USE_RERANKER,
)

import pandas as pd

from enrichment.diet_rules import find_excluded, find_violations
from retrieval.bm25_retriever import load_bm25_index, query_bm25
from retrieval.embedder import load_embedder
from retrieval.reranker import rerank
from retrieval.vector_store import load_vector_store, query_dense

log = logging.getLogger(__name__)

BUILD_COMMAND = "python -m scripts.build_index"


class IndexNotReadyError(RuntimeError):
    """The search index is missing or incomplete."""


@dataclass
class SearchIndex:
    df: pd.DataFrame
    bm25: object
    collection: object
    embedder: object


def load_search_index() -> SearchIndex:
    """Load the recipes and both indexes, or explain how to build them."""
    missing = [p for p in (DATAFRAME_PATH, BM25_INDEX_PATH, CHROMA_DB_PATH) if not os.path.exists(p)]
    if missing:
        names = ", ".join(os.path.basename(p) for p in missing)
        raise IndexNotReadyError(
            f"The recipe index has not been built yet (missing: {names}).\n"
            f"Build it once with:  {BUILD_COMMAND}"
        )
    df = pd.read_parquet(DATAFRAME_PATH)
    bm25 = load_bm25_index()
    try:
        collection = load_vector_store()
        vectors = collection.count()
    except Exception as error:
        raise IndexNotReadyError(
            f"The vector store could not be opened ({error}).\nRebuild it with:  {BUILD_COMMAND}"
        ) from error
    # Rows are matched by position, so all three must come from the same build.
    if not len(df) == bm25.corpus_size == vectors:
        raise IndexNotReadyError(
            f"The index files do not match each other ({len(df)} recipes, "
            f"{bm25.corpus_size} keyword entries, {vectors} vectors).\n"
            f"Rebuild them with:  {BUILD_COMMAND}"
        )
    return SearchIndex(df, bm25, collection, load_embedder())


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Merge ranked lists: each item scores 1 / (k + rank) per list it appears in."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def _to_recipe(index: SearchIndex, row_number: int) -> dict:
    row = index.df.iloc[row_number]
    return {
        "title": row["title"],
        "ingredients": list(row["ingredients"]),  # parquet returns a numpy array
        "directions": row["directions"],
        "full_text": row["full_text"],
        "df_index": int(row_number),
    }


def hybrid_retrieve(
    query: str,
    index: SearchIndex,
    exclusions: list[str] | None = None,
    diets: list[str] | None = None,
    original_query: str | None = None,
    top_k: int = TOP_K,
) -> list[dict]:
    """Return up to `top_k` recipes that respect the exclusions and diets.

    `query` is the expanded keyword query used for search. `original_query` is
    what the user typed, which the reranker understands better.

    An empty list means no recipe satisfied the filters. The filters are never
    dropped to fill the results.
    """
    accepted: list[dict] = []
    # Strict filters can empty the first pool, so widen the search if needed.
    for widen in (1, 5, 25):
        fused = reciprocal_rank_fusion([
            query_bm25(index.bm25, query, BM25_CANDIDATES * widen),
            query_dense(index.collection, index.embedder, query, DENSE_CANDIDATES * widen),
        ])
        accepted = []
        for row_number in fused:
            recipe = _to_recipe(index, row_number)
            if find_excluded([recipe["title"], *recipe["ingredients"]], exclusions):
                continue
            if diets and find_violations(recipe["ingredients"], diets):
                continue
            accepted.append(recipe)
            if len(accepted) == max(RERANK_TOP_N, top_k):
                break
        if len(accepted) >= top_k or not (exclusions or diets):
            break
    if not USE_RERANKER:
        return accepted[:top_k]
    return rerank(original_query or query, accepted, top_n=top_k)
