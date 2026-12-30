"""One call that costs, scores and suggests substitutes for a recipe."""
from enrichment.cost_estimator import estimate_cost
from enrichment.ingredient_parser import names_match, parse_ingredient
from enrichment.recipe_scorer import ALWAYS_AVAILABLE, score_recipe, verdict
from enrichment.substitution_model import get_substitutes


def find_missing(recipe_ingredients: list[str], pantry: list[str]) -> list[str]:
    return [
        item for item in recipe_ingredients
        if parse_ingredient(item).name not in ALWAYS_AVAILABLE
        and not any(names_match(parse_ingredient(item).name, have) for have in pantry)
    ]


def analyse_recipe(
    recipe_steps: list[str],
    recipe_ingredients: list[str],
    available_ingredients: list[str] | None = None,
    dietary_restrictions=None,
    available_appliances: list[str] | None = None,
    max_time_minutes: float | None = None,
    estimated_time_minutes: float | None = None,
    max_budget: float | None = None,
    servings: int = 2,
    top_k_substitutes: int = 3,
) -> dict:
    """Return cost, score, verdict, missing ingredients and their substitutes."""
    cost = estimate_cost(recipe_ingredients, servings=servings)
    score = score_recipe(
        recipe_steps, recipe_ingredients, available_ingredients, dietary_restrictions,
        available_appliances, max_time_minutes, estimated_time_minutes,
        max_budget, cost["total_cost_value"],
    )
    missing = find_missing(recipe_ingredients, available_ingredients) if available_ingredients else []
    return {
        "cost": cost,
        "score": score,
        "verdict": verdict(score["overall_score"]),
        "missing_ingredients": missing,
        "substitutions": {
            item: get_substitutes(item, top_k_substitutes, dietary_restrictions)
            for item in missing if parse_ingredient(item).name
        },
    }
