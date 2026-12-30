"""Heuristic recipe score: a weighted average of coherence, constraints and pantry fit.

This is a rule-based score, not a learned or search-based one. Parts that cannot
be judged (for example pantry fit with no pantry given) are None and are left
out of the average.
"""
import re

import numpy as np

from enrichment.diet_rules import DIET_RULES, find_violations, normalize_diets
from enrichment.ingredient_parser import canonical_name, names_match, parse_ingredient
from enrichment.substitution_model import get_substitutes
from generation.recipe_parser import total_minutes, waiting_times
from retrieval.embedder import load_embedder

WEIGHTS = {"coherence": 0.3, "constraint": 0.4, "feasibility": 0.3}
ALWAYS_AVAILABLE = {"water", "ice"}

# Usual order of actions in a recipe.
COOKING_STAGES = [
    ["wash", "soak", "clean", "peel", "chop", "dice", "slice", "grate", "grind", "mince",
     "marinate", "prepare", "cut"],
    ["heat", "warm", "boil", "preheat", "melt"],
    ["add", "saute", "sauté", "fry", "temper", "splutter", "crackle", "roast", "toast", "brown"],
    ["cook", "simmer", "stir", "mix", "combine", "pour", "bake", "steam", "knead"],
    ["garnish", "serve", "season", "adjust", "rest", "cool", "plate"],
]

# Cooking methods and the appliances that can do them. Hand work such as mixing
# is left out because it never rules out a recipe. Longer phrases come first so
# "pressure cook" and "air fry" are not also counted as something else.
METHOD_APPLIANCES = {
    "pressure cook": {"pressure cooker"},
    "air fry":       {"air fryer"},
    "deep fry":      {"stovetop"},
    "stir fry":      {"stovetop"},
    "microwave":     {"microwave"},
    "bake":          {"oven", "air fryer"},
    "preheat oven":  {"oven"},
    "grill":         {"oven", "air fryer", "stovetop"},
    "roast":         {"oven", "air fryer", "stovetop"},
    "toast":         {"oven", "air fryer", "stovetop"},
    "steam":         {"stovetop", "pressure cooker", "microwave"},
    "boil":          {"stovetop", "pressure cooker", "microwave"},
    "saute":         {"stovetop"},
    "simmer":        {"stovetop", "pressure cooker"},
    "temper":        {"stovetop"},
    "fry":           {"stovetop"},
}

# Labels used by the UI. Only the "only" options rule out the stovetop.
APPLIANCE_LABELS = {
    "stovetop only":   ["stovetop"],
    "microwave only":  ["microwave"],
    "oven":            ["oven", "stovetop"],
    "air fryer":       ["air fryer", "stovetop"],
    "pressure cooker": ["pressure cooker", "stovetop"],
}


def _mentions(text: str, word: str) -> bool:
    """Match a verb in its common forms: fry, fries, fried, frying."""
    stem = re.escape(word)
    if word.endswith("y"):
        stem = rf"{re.escape(word[:-1])}(?:y|ie)"
    elif word.endswith("e"):
        stem = rf"{re.escape(word[:-1])}e?"
    last = re.escape(word[-1])
    return re.search(rf"\b{stem}{last}?(?:s|es|d|ed|ing)?\b", text) is not None


def coherence_score(steps: list[str]) -> float:
    """How well steps relate to each other and follow the usual cooking order."""
    if len(steps) < 2:
        return 0.5  # too short to judge

    vectors = load_embedder().encode(steps, normalize_embeddings=True, show_progress_bar=False)
    flow = float(np.mean(np.clip(np.sum(vectors[:-1] * vectors[1:], axis=1), 0, 1)))

    stages = []
    for step in steps:
        text = step.lower()
        stage = next((i for i, words in enumerate(COOKING_STAGES)
                      if any(_mentions(text, w) for w in words)), None)
        if stage is not None:
            stages.append(stage)
    order = 0.5
    if len(stages) >= 2:
        order = sum(a <= b for a, b in zip(stages, stages[1:])) / (len(stages) - 1)
    return round(0.6 * flow + 0.4 * order, 4)


def appliance_score(recipe_text: str, appliances: list[str]) -> float | None:
    """Share of the recipe's cooking methods the available appliances can do."""
    text = re.sub(r"[-\s]+", " ", recipe_text.lower())
    text = re.sub(r"\bbaking (?:powder|soda)\b", " ", text)  # ingredients, not a method
    available = {a.lower().strip() for a in appliances}
    results = []
    for method, suitable in METHOD_APPLIANCES.items():
        if _mentions(text, method):
            results.append(bool(suitable & available))
            stem = re.escape(method[:-1])
            text = re.sub(rf"\b{stem}\w*", " ", text)
    return sum(results) / len(results) if results else None


def _limit_score(actual: float, limit: float) -> float:
    """1.0 within the limit, falling to 0 at twice the limit."""
    return 1.0 if actual <= limit else max(0.0, 1.0 - (actual - limit) / limit)


def constraint_checks(
    recipe_text, ingredients, diets=None, appliances=None,
    max_time=None, estimated_time=None, max_budget=None, estimated_cost=None,
) -> dict[str, float]:
    """Score each constraint the user gave. Ones that cannot be checked are left out."""
    checks = {}
    for diet in normalize_diets(diets):
        if diet in DIET_RULES:
            violations = find_violations(ingredients, diet)
            checks[diet] = max(0.0, 1.0 - 0.25 * len(violations))
    if appliances:
        score = appliance_score(recipe_text, appliances)
        if score is not None:
            checks["appliance"] = score
    if max_time and estimated_time:
        checks["time"] = _limit_score(estimated_time, max_time)
    if max_budget and estimated_cost is not None:
        checks["budget"] = _limit_score(estimated_cost, max_budget)
    return {name: round(value, 4) for name, value in checks.items()}


def feasibility_score(ingredients: list[str], pantry: list[str] | None) -> float | None:
    """1.0 per ingredient at home, 0.6 if a substitute is, otherwise 0."""
    pantry = [item for item in (pantry or []) if canonical_name(item)]
    if not pantry:
        return None
    scores = []
    for ingredient in ingredients:
        name = parse_ingredient(ingredient).name
        if name in ALWAYS_AVAILABLE or any(names_match(name, item) for item in pantry):
            scores.append(1.0)
            continue
        substitutes = get_substitutes(name, top_k=5) if name else []
        found = any(names_match(s["ingredient"], item) for s in substitutes for item in pantry)
        scores.append(0.6 if found else 0.0)
    return round(float(np.mean(scores)), 4)


def score_recipe(
    recipe_steps: list[str],
    recipe_ingredients: list[str],
    available_ingredients: list[str] | None = None,
    dietary_restrictions=None,
    available_appliances: list[str] | None = None,
    max_time_minutes: float | None = None,
    estimated_time_minutes: float | None = None,
    max_budget: float | None = None,
    estimated_cost: float | None = None,
) -> dict:
    """Combine all parts into one score between 0 and 1.

    Raises ValueError when there is no recipe to score.
    """
    if not recipe_steps or not recipe_ingredients:
        raise ValueError("a recipe needs at least one ingredient and one step")

    waiting = waiting_times(recipe_steps, recipe_ingredients)
    total_time = total_minutes(estimated_time_minutes, waiting)
    checks = constraint_checks(
        " ".join(recipe_steps), recipe_ingredients, dietary_restrictions, available_appliances,
        max_time_minutes, total_time, max_budget, estimated_cost,
    )
    parts = {
        "coherence": coherence_score(recipe_steps),
        "constraint": round(float(np.mean(list(checks.values()))), 4) if checks else None,
        "feasibility": feasibility_score(recipe_ingredients, available_ingredients),
    }
    used = {name: WEIGHTS[name] for name, value in parts.items() if value is not None}
    total = sum(used.values())
    overall = sum(parts[name] * weight for name, weight in used.items()) / total
    return {
        "coherence_score": parts["coherence"],
        "constraint_score": parts["constraint"],
        "feasibility_score": parts["feasibility"],
        "constraint_checks": checks,
        "total_time_minutes": total_time,
        "waiting_minutes": waiting,
        "overall_score": round(overall, 4),
        "weights_used": {name: round(weight / total, 4) for name, weight in used.items()},
    }


def verdict(score: float) -> str:
    if score >= 0.75:
        return "Excellent"
    if score >= 0.55:
        return "Good"
    if score >= 0.35:
        return "Fair"
    return "Needs improvement"
