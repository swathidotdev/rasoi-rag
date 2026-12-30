"""Quality metrics for a generated recipe.

Inspired by the RAGAS metrics but not the same: these compare ingredients and
embeddings directly instead of asking another LLM, so they are free and
repeatable, and less nuanced.

  ingredient_grounding  share of ingredients found in the references or pantry
  query_relevance       text similarity between the request and the recipe
  retrieval_precision   share of references with 3+ ingredients in common
  pantry_usage          share of the user's ingredients that the recipe uses
"""
import os
import threading

from config import EVAL_RESULTS_PATH, METRIC_WEIGHTS, OVERLAP_THRESHOLD

import pandas as pd

from enrichment.ingredient_parser import canonical_name, names_match, parse_ingredient

# In nearly every recipe, so they say nothing about whether two recipes are alike.
_UBIQUITOUS = {"salt", "water", "ice", "oil", "refined oil", "sunflower oil", "sugar"}
_save_lock = threading.Lock()


def _names(ingredients) -> list[str]:
    return [n for n in dict.fromkeys(parse_ingredient(i).name for i in ingredients) if n]


def ingredient_grounding(ingredients: list[str], references: list[dict], pantry=()) -> float:
    names = [n for n in _names(ingredients) if n not in _UBIQUITOUS]
    if not names:
        return 0.0
    known = [canonical_name(p) for p in pantry]
    for reference in references:
        known += _names(reference["ingredients"])
    known = list(dict.fromkeys(known))
    grounded = sum(any(names_match(name, k) for k in known) for name in names)
    return round(grounded / len(names), 4)


def query_relevance(query: str, recipe_text: str, embedder) -> float:
    a, b = embedder.encode([query, recipe_text], normalize_embeddings=True, show_progress_bar=False)
    return round(max(0.0, float(a @ b)), 4)


def retrieval_precision(
    ingredients: list[str], references: list[dict], threshold: int = OVERLAP_THRESHOLD
) -> float:
    if not references:
        return 0.0
    names = [n for n in _names(ingredients) if n not in _UBIQUITOUS]
    relevant = 0
    for reference in references:
        reference_names = _names(reference["ingredients"])
        shared = sum(any(names_match(n, r) for r in reference_names) for n in names)
        relevant += shared >= threshold
    return round(relevant / len(references), 4)


def pantry_usage(ingredients: list[str], pantry: list[str] | None) -> float | None:
    """None when the user listed no ingredients."""
    pantry = [p for p in (pantry or []) if canonical_name(p)]
    if not pantry:
        return None
    names = _names(ingredients)
    return round(sum(any(names_match(p, n) for n in names) for p in pantry) / len(pantry), 4)


def evaluate_recipe(query, recipe_text, ingredients, references, pantry, embedder) -> dict:
    """All metrics plus a weighted overall score. Missing metrics are left out of it."""
    scores = {
        "ingredient_grounding": ingredient_grounding(ingredients, references, pantry or ()),
        "query_relevance": query_relevance(query, recipe_text, embedder),
        "retrieval_precision": retrieval_precision(ingredients, references),
        "pantry_usage": pantry_usage(ingredients, pantry),
    }
    used = {name: METRIC_WEIGHTS[name] for name, value in scores.items() if value is not None}
    overall = sum(scores[name] * weight for name, weight in used.items()) / sum(used.values())
    return {**scores, "overall_score": round(overall, 4)}


def load_results(path: str = EVAL_RESULTS_PATH) -> pd.DataFrame:
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def save_result(query: str, recipe_text: str, scores: dict, path: str = EVAL_RESULTS_PATH) -> None:
    """Add one row, replacing an earlier evaluation of the same query and recipe."""
    row = {"query": query, "recipe": " ".join(recipe_text.split())[:200], **scores}
    with _save_lock:
        old = load_results(path)
        if not old.empty:
            old = old[~((old["query"] == row["query"]) & (old["recipe"] == row["recipe"]))]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rows = [*old.to_dict("records"), row]
        pd.DataFrame(rows).to_csv(path, index=False)
