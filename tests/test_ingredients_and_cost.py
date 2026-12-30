import pytest

from enrichment.cost_estimator import estimate_cost, parse_budget
from enrichment.ingredient_parser import names_match, parse_ingredient


def cost_of(text):
    return estimate_cost([text])["total_cost_value"]


@pytest.mark.parametrize("text, quantity, unit, name", [
    ("200 g paneer", 200, "g", "paneer"),
    ("200g paneer", 200, "g", "paneer"),
    ("1 1/2 cups rice", 1.5, "cup", "rice"),
    ("1½ cups Basmati rice - soaked", 1.5, "cup", "basmati rice"),
    ("1-1/2 cups milk", 1.5, "cup", "milk"),
    ("2-3 Green Chillies - slit", 2.5, None, "green chili"),
    ("6 cloves Garlic - chopped", 6, "piece", "garlic"),
    ("4 cloves", 4, None, "clove"),
    ("1 can (400 g) chickpeas", 400, "g", "chickpea"),
    ("1 tsp Turmeric powder (Haldi)", 1, "tsp", "turmeric"),
    ("Salt - to taste", None, None, "salt"),
])
def test_parse_ingredient(text, quantity, unit, name):
    parsed = parse_ingredient(text)
    assert (parsed.quantity, parsed.unit, parsed.name) == (quantity, unit, name)


def test_names_match_on_whole_words():
    assert names_match("2 red onions", "onion")
    assert not names_match("rice", "ice")
    assert not names_match("eggplant", "egg")


@pytest.mark.parametrize("text, expected", [
    ("200 g paneer", 80), ("200g paneer", 80), ("500 ml milk", 28), ("1 kg potatoes", 25),
    ("500 g chicken", 140), ("1 egg", 7), ("2 onions", 6), ("boiling water", 0),
])
def test_costs(text, expected):
    assert cost_of(text) == expected


def test_spoonful_costs_less_than_a_pack():
    assert cost_of("2 tbsp ghee") < 20


@pytest.mark.parametrize("text, match", [
    ("1 cup coconut milk", "coconut milk"), ("2 tbsp peanut butter", "peanut butter"),
    ("1 eggplant", "eggplant"), ("butternut squash", None), ("dragonfruit", None),
])
def test_price_matching(text, match):
    assert estimate_cost([text])["breakdown"][0]["matched_to"] == match


def test_missing_prices_are_reported():
    result = estimate_cost(["200 g paneer", "dragonfruit"], servings=2)
    assert not result["is_complete"]
    assert result["ingredients_not_found"] == ["dragonfruit"]
    assert result["cost_per_serving"] == "₹40"
    assert estimate_cost(["dragonfruit"])["total_cost"] is None


@pytest.mark.parametrize("ingredients, servings", [
    ("onion", 2), ([], 2), (["onion"], 0), (["onion"], 1.5), ([1], 2),
])
def test_invalid_input(ingredients, servings):
    with pytest.raises(ValueError):
        estimate_cost(ingredients, servings)


def test_parse_budget():
    assert parse_budget("under ₹200") == 200
    assert parse_budget("₹50 per person", 4) == 200
    assert parse_budget("cheap") is None
