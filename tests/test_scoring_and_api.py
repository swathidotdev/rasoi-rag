import pytest

from app.api import create_app
from enrichment.recipe_scorer import APPLIANCE_LABELS, appliance_score, score_recipe
from enrichment.substitution_model import get_substitutes
from evaluation import metrics

STEPS = ["Fry the onions", "Simmer the dal"]
ITEMS = ["1 cup toor dal", "1 onion"]


def names(*args, **kwargs):
    return [s["ingredient"] for s in get_substitutes(*args, **kwargs)]


# ── Substitution ──────────────────────────────────────────────
def test_vegan_substitutes_for_dairy():
    assert names("milk", dietary_restrictions=["vegan"]) == ["coconut milk", "almond milk"]
    assert names("cream", dietary_restrictions=["vegan"]) == ["coconut milk", "cashew cream"]
    assert "coconut milk" in names("yogurt", dietary_restrictions=["vegan"])


def test_quantities_and_plurals_reach_the_curated_list():
    assert names("2 tbsp ghee")[0] == "butter"
    assert "onion" not in names("onions") and "shallots" in names("onions")


def test_unknown_words_give_nothing():
    assert names("xyzzy") == []


def test_fallback_stays_in_the_same_food_group():
    results = get_substitutes("salmon")
    assert results and all(r["source"] == "embedding" for r in results)
    assert "sea trout" in [r["ingredient"] for r in results]


# ── Recipe score ──────────────────────────────────────────────
def test_appliance_labels():
    def score(label, steps):
        return appliance_score(steps, APPLIANCE_LABELS[label])
    assert score("stovetop only", "Fry the onions and simmer") == 1
    assert score("microwave only", "Microwave for 2 minutes") == 1
    assert score("stovetop only", "Pressure cook the dal") == 0
    assert score("oven", "Fry the onions, then bake") == 1
    assert score("microwave only", "Mix and serve") is None
    assert score("microwave only", "Add baking powder, then microwave") == 1


def test_time_and_budget_change_the_score():
    def checks(**limits):
        return score_recipe(STEPS, ITEMS, **limits)["constraint_checks"]
    assert checks(max_time_minutes=20, estimated_time_minutes=120) == {"time": 0}
    assert checks(max_time_minutes=60, estimated_time_minutes=30) == {"time": 1}
    assert checks(max_budget=100, estimated_cost=150) == {"budget": 0.5}


def test_hidden_waiting_time_breaks_the_time_limit():
    steps = ["Grind the rice and dal", "Ferment the batter for 12 hours", "Cook the dosas"]
    score = score_recipe(steps, ITEMS, max_time_minutes=60, estimated_time_minutes=60)
    assert score["constraint_checks"] == {"time": 0} and score["total_time_minutes"] == 780


def test_nothing_to_check_is_not_a_perfect_score():
    score = score_recipe(STEPS, ITEMS)
    assert score["constraint_score"] is None and score["feasibility_score"] is None
    assert score["overall_score"] == score["coherence_score"]


def test_pantry_fit():
    assert score_recipe(STEPS, ITEMS, ["toor dal", "onions"])["feasibility_score"] == 1
    assert score_recipe(STEPS, ITEMS, ["moong dal"])["feasibility_score"] == 0.3
    assert score_recipe(STEPS, ITEMS, ["chocolate"])["feasibility_score"] == 0


def test_empty_recipe_is_not_scored():
    with pytest.raises(ValueError):
        score_recipe([], [])


# ── Metrics ───────────────────────────────────────────────────
def test_metrics_compare_ingredients_only():
    dal = [{"ingredients": ["toor dal", "2 onions", "tomatoes", "salt"]}]
    cake = [{"ingredients": ["flour", "sugar", "salt", "water", "oil"]}]
    recipe = ["1 cup toor dal", "1 onion", "2 tomatoes", "salt", "oil"]
    assert metrics.ingredient_grounding(recipe, dal) == 1
    assert metrics.ingredient_grounding(recipe, cake) == 0
    assert metrics.retrieval_precision(recipe, dal + cake) == 0.5
    assert metrics.pantry_usage(recipe, ["onion", "paneer"]) == 0.5
    assert metrics.pantry_usage(recipe, []) is None


def test_same_evaluation_is_saved_once(tmp_path):
    path = str(tmp_path / "results.csv")
    metrics.save_result("dal", "recipe", {"overall_score": 0.5}, path)
    metrics.save_result("dal", "recipe", {"overall_score": 0.6}, path)
    metrics.save_result("dal", "another", {"overall_score": 0.7}, path)
    assert metrics.load_results(path)["overall_score"].tolist() == [0.6, 0.7]


# ── API ───────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


RECIPE = {"recipe_steps": STEPS, "recipe_ingredients": ITEMS}


def test_api_success(client):
    assert client.get("/").json["status"] == "running"
    reply = client.post("/substitute", json={"ingredient": "butter", "dietary_restrictions": ["vegan"]})
    assert reply.json["substitutes"][0]["ingredient"] == "coconut oil"
    assert client.post("/cost", json={"ingredients": ["200 g paneer"]}).json["total_cost"] == "₹80"
    assert client.post("/score", json=RECIPE).json["overall_score"] > 0
    reply = client.post("/pipeline", json={**RECIPE, "available_ingredients": ["toor dal"]}).json
    assert reply["missing_ingredients"] == ["1 onion"] and reply["substitutions"]["1 onion"]


@pytest.mark.parametrize("path, body", [
    ("/score", None), ("/score", {}), ("/pipeline", None), ("/substitute", {"ingredient": 5}),
    ("/substitute", {"ingredient": "ghee", "top_k": 0}), ("/cost", {"ingredients": "onion"}),
    ("/cost", {"ingredients": []}), ("/cost", {"ingredients": [1]}),
    ("/cost", {"ingredients": ["onion"], "servings": 0}),
    ("/score", {**RECIPE, "max_time_minutes": "soon"}),
])
def test_api_bad_input(client, path, body):
    reply = client.post(path, json=body)
    assert reply.status_code == 400 and reply.json["error"]
