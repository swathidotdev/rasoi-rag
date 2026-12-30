"""Generate recipes for sample requests and score them.

Usage: python -m scripts.evaluate [--limit 3]

Needs GROQ_API_KEY, because it scores real generated recipes.
"""
import argparse
import logging
import sys

import config  # noqa: F401  (must come before torch)

import pandas as pd

from evaluation.metrics import evaluate_recipe, save_result
from generation.groq_client import LLMError, has_api_key
from generation.llm import generate_recipe
from retrieval.hybrid_retriever import IndexNotReadyError, hybrid_retrieve, load_search_index
from retrieval.query_expander import optimize_query

# (request, ingredients at home)
SAMPLES = [
    ("quick curry with leftover boiled potatoes", ["potato", "onion", "tomato"]),
    ("eggless cake without chocolate", ["maida", "sugar", "milk"]),
    ("spicy chicken curry under 45 minutes", ["chicken", "onion", "yogurt"]),
    ("gluten free breakfast", ["rice", "coconut"]),
    ("pasta with no cream", ["pasta", "tomato", "garlic"]),
    ("dessert with ripe bananas", ["banana", "milk"]),
    ("vegetable rice, no meat", ["rice", "carrot", "peas"]),
    ("vegan spinach curry", ["spinach", "chickpea", "tomato"]),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=len(SAMPLES), help="number of requests to run")
    limit = parser.parse_args().limit
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("generation.groq_client").setLevel(logging.INFO)  # show waiting

    if not has_api_key():
        sys.exit("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    try:
        index = load_search_index()
    except IndexNotReadyError as error:
        sys.exit(str(error))

    rows = []
    for request, pantry in SAMPLES[:limit]:
        query = optimize_query(request)
        references = hybrid_retrieve(
            query["optimized_query"], index, query["exclusions"], query["diets"], request
        )
        if not references:
            print(f"No matching recipes: {request}")
            continue
        try:
            recipe = generate_recipe(request, references, {
                "ingredients": pantry, "diets": query["diets"], "exclusions": query["exclusions"],
            })
        except LLMError as error:
            print(f"Generation failed: {request} ({error})")
            continue
        scores = evaluate_recipe(
            request, recipe.text, recipe.parsed.ingredients, references, pantry, index.embedder
        )
        save_result(request, recipe.text, scores)
        rows.append({"request": request, **scores, "rule_problems": len(recipe.problems)})
        print(f"Scored: {request}")

    if not rows:
        sys.exit("No recipes were scored.")
    table = pd.DataFrame(rows)
    print("\n" + table.to_string(index=False, float_format="{:.2f}".format))
    print("\nAverages\n" + table.drop(columns="request").mean().round(3).to_string())


if __name__ == "__main__":
    main()
