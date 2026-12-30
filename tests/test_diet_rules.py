import pytest

from enrichment.diet_rules import detect_diets, find_excluded, find_violations, normalize_diets


@pytest.mark.parametrize("ingredient, diet", [
    ("2 tbsp ghee", "Vegan"), ("cheese", "Vegan"), ("1 tbsp honey", "Vegan"),
    ("bacon", "Vegetarian"), ("2 eggs", "Vegetarian"), ("shrimp", "Vegetarian"),
    ("gelatin", "Vegetarian"), ("halal bacon", "Vegetarian"),
    ("all-purpose flour", "Gluten-free"), ("spaghetti", "Gluten-free"), ("soy sauce", "Gluten-free"),
    ("Onion- chopped", "Jain"), ("ghee", "Dairy-free"),
    ("pork", "Halal"), ("2 tbsp white wine", "Halal"), ("gelatin", "Halal"),
])
def test_banned(ingredient, diet):
    assert find_violations([ingredient], diet) == [ingredient]


@pytest.mark.parametrize("ingredient, diet", [
    ("1 cup coconut milk", "Vegan"), ("almond milk (badam milk)", "Vegan"), ("eggplant", "Vegan"),
    ("butternut squash", "Vegan"), ("peanut butter", "Vegan"), ("egg-free mayonnaise", "Vegan"),
    ("oyster mushrooms", "Vegetarian"), ("rice flour", "Gluten-free"), ("buckwheat", "Gluten-free"),
    ("gluten-free bread", "Gluten-free"), ("wine vinegar", "Halal"), ("turkey bacon", "Halal"),
    ("chicken", "Halal"),
])
def test_allowed(ingredient, diet):
    assert find_violations([ingredient], diet) == []


def test_diet_names():
    assert normalize_diets(["Gluten-free", "gluten free", "None", "keto"]) == ["gluten_free"]
    assert detect_diets("gluten free vegan cake") == ["vegan", "gluten_free"]
    assert detect_diets("non-vegetarian biryani") == []


def test_exclusions_use_whole_words_and_groups():
    items = ["2 eggs", "eggplant", "coconut", "cashews", "chicken"]
    assert find_excluded(items, ["egg"]) == ["2 eggs"]
    assert find_excluded(items, ["nut"]) == ["cashews"]
    assert find_excluded(items, ["meat"]) == ["chicken"]
    assert find_excluded(items, []) == []
