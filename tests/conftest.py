"""Shared fixtures. Tests never call Groq and never touch the real data folder."""
import os
import tempfile

# Set before config is imported. An empty key also stops a real one in .env being used.
os.environ["RECIPE_BASE_DIR"] = tempfile.mkdtemp(prefix="rasoirag-tests-")
os.environ["GROQ_API_KEY"] = ""

import config  # noqa: E402,F401
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

GOOD_RECIPE = """Recipe Name: Simple Dal

Ingredients:
- 200 g toor dal
- 1 onion, chopped
- 2 tomatoes
- 1 tbsp coconut oil
- 1 tsp cumin seeds

Instructions:
1. Wash and soak the dal.
2. Boil the dal until soft.
3. Fry the onion, cumin and tomatoes.
4. Mix, simmer and serve.

Estimated Time: 40 minutes
Serves: 4"""

# (title, ingredients, directions) written for these tests
_RECIPES = [
    ("Toor Dal Tadka", "1 cup toor dal,1 onion - chopped,2 tomatoes,1 tsp cumin seeds,1 tbsp oil", "Boil the dal.Fry the rest and mix."),
    ("Paneer Butter Masala", "200 g paneer,2 tbsp butter,3 tomatoes,1/4 cup cream", "Cook the tomatoes. Add paneer and cream."),
    ("Chicken Curry", "500 g chicken,2 onions,1 tbsp ginger garlic paste,1/2 cup curd", "Brown the onions. Add chicken and simmer."),
    ("Chana Masala", "1 cup chickpeas,1 onion,2 tomatoes,1 tsp garam masala", "Pressure cook the chickpeas. Simmer in masala."),
    ("Egg Bhurji", "4 eggs,1 onion,1 green chilli,1 tbsp oil", "Scramble the eggs with onion."),
    ("Aloo Gobi", "2 potatoes,1 cauliflower,1 tsp turmeric powder,1 tbsp oil", "Fry the potatoes. Add cauliflower and cover."),
    ("Coconut Rice", "1 cup rice,1/2 cup grated coconut,10 curry leaves,1 tbsp coconut oil", "Cook the rice. Temper and mix."),
    ("Spinach Soup", "1 bunch spinach,1 cup coconut milk,1 tsp pepper", "Boil the spinach. Blend with coconut milk."),
    ("Wheat Roti", "2 cups whole wheat flour,1/2 cup water,1 tsp salt", "Knead the dough. Roll and cook."),
    ("Fruit Custard", "2 cups milk,2 bananas,3 tbsp sugar", "Heat the milk. Add fruit and chill."),
    ("दाल", "दाल,नमक,पानी", "पकाएं"),
    ("Too Short", "salt,water", "Mix."),
]


@pytest.fixture(scope="session")
def raw_recipes():
    return pd.DataFrame([{
        "TranslatedRecipeName": title, "TranslatedIngredients": ingredients,
        "TranslatedInstructions": directions, "Cuisine": "Indian", "Course": "Lunch", "URL": "",
    } for title, ingredients, directions in _RECIPES])


@pytest.fixture(scope="session")
def index(raw_recipes):
    from retrieval.hybrid_retriever import load_search_index
    from scripts.build_index import build_index
    assert build_index(raw_recipes) == 10
    return load_search_index()


@pytest.fixture
def groq(monkeypatch):
    """Queue replies for recipe generation. Records the prompts that were sent."""
    from generation import llm

    class Fake:
        replies, prompts = [], []

    fake = Fake()
    fake.replies, fake.prompts = [GOOD_RECIPE], []

    def call(messages, **_):
        fake.prompts.append(messages[-1]["content"])
        reply = fake.replies.pop(0) if len(fake.replies) > 1 else fake.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(llm, "call_groq", call)
    return fake
