"""Suggest ingredient substitutes.

1. A curated list of Indian substitutions, kept in its order of preference.
2. If nothing curated fits, other ingredients ranked by shared FlavorDB flavour
   molecules and MiniLM text similarity, with a small boost for Indian items.
   Only the same kind of food is considered, e.g. a cereal for a cereal.
"""
import json
import os
from functools import lru_cache

import numpy as np

from enrichment.data.indian_ingredients import INDIAN_INGREDIENTS
from enrichment.data.indian_substitutes_kb import INDIAN_SUBSTITUTES_KB
from enrichment.diet_rules import normalize_diets, violating_terms
from enrichment.ingredient_parser import canonical_name, names_match, parse_ingredient
from retrieval.embedder import load_embedder

FLAVORDB_PATH = os.path.join(os.path.dirname(__file__), "data", "flavordb.json")

# Below these text similarities a suggestion is noise, so return nothing instead.
# Ingredients missing from FlavorDB have no category to check, so they need more.
MIN_SIMILARITY = 0.35
MIN_SIMILARITY_UNKNOWN = 0.6

_CURATED = {parse_ingredient(key).name: values for key, values in INDIAN_SUBSTITUTES_KB.items()}
_INDIAN = {name.lower().strip() for name in INDIAN_INGREDIENTS}


@lru_cache(maxsize=1)
def _flavordb() -> list[dict]:
    with open(FLAVORDB_PATH, encoding="utf-8") as f:
        return [entry for entry in json.load(f) if entry["flavor_molecules"]]


@lru_cache(maxsize=1)
def _flavor_map() -> dict[str, set[str]]:
    return {e["name"].lower().strip(): set(e["flavor_molecules"]) for e in _flavordb()}


@lru_cache(maxsize=1)
def _categories() -> dict[str, str]:
    """Food group per ingredient, e.g. "Vegetable-Root" -> "vegetable"."""
    return {
        canonical_name(e["name"]): e["category"].lower().split("-")[0].strip()
        for e in _flavordb()
    }


@lru_cache(maxsize=1)
def _candidates() -> tuple[list[str], np.ndarray]:
    """All possible substitutes and their embeddings, computed on first use."""
    names = sorted(set(_flavor_map()) | _INDIAN)
    return names, load_embedder().encode(
        names, normalize_embeddings=True, show_progress_bar=False
    )


def flavor_score(a: str, b: str) -> float:
    """Share of flavour molecules two ingredients have in common (Jaccard)."""
    first, second = _flavor_map().get(a, set()), _flavor_map().get(b, set())
    union = first | second
    return len(first & second) / len(union) if union else 0.0


def _result(name, query, similarity, source, alpha, indian_boost) -> dict:
    flavor = flavor_score(query, name)
    is_indian = name in _INDIAN
    score = alpha * flavor + (1 - alpha) * similarity + (indian_boost if is_indian else 0.0)
    return {
        "ingredient": name,
        "flavor_similarity": round(flavor, 4),
        "embedding_similarity": round(similarity, 4),
        "is_indian": is_indian,
        "source": source,
        "final_score": round(score, 4),
    }


def get_substitutes(
    ingredient: str,
    top_k: int = 5,
    dietary_restrictions=None,
    alpha: float = 0.5,
    indian_boost: float = 0.15,
) -> list[dict]:
    """Return up to `top_k` substitutes that respect the diets.

    Curated results come first, best choice first. An empty list means nothing
    suitable was found.
    """
    if not isinstance(ingredient, str) or not ingredient.strip():
        raise ValueError("ingredient must be a non-empty string")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a whole number of 1 or more")

    query = parse_ingredient(ingredient).name
    if not query:
        return []
    diets = normalize_diets(dietary_restrictions)

    def allowed(name: str) -> bool:
        return canonical_name(name) != query and not violating_terms(name, diets)

    embedder = load_embedder()
    query_vec = embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]

    curated = [name for name in _CURATED.get(query, []) if allowed(name)][:top_k]
    if curated:
        vectors = embedder.encode(curated, normalize_embeddings=True, show_progress_bar=False)
        return [
            _result(name, query, float(vec @ query_vec), "curated_kb", alpha, indian_boost)
            for name, vec in zip(curated, vectors)
        ]

    names, vectors = _candidates()
    similarities = vectors @ query_vec
    category = _categories().get(query)
    minimum = MIN_SIMILARITY if category else MIN_SIMILARITY_UNKNOWN
    results = [
        _result(names[i], query, float(similarities[i]), "embedding", alpha, indian_boost)
        for i in np.flatnonzero(similarities >= minimum)
        if allowed(names[i])
        and not names_match(names[i], query)
        and (category is None or _categories().get(canonical_name(names[i])) == category)
    ]
    return sorted(results, key=lambda r: r["final_score"], reverse=True)[:top_k]
