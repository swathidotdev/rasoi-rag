import os
import shutil

import numpy as np
import pytest

from app import gradio_app as ui
from config import BM25_INDEX_PATH, DATAFRAME_PATH
from generation.groq_client import LLMError
from retrieval.bm25_retriever import query_bm25
from retrieval.hybrid_retriever import (
    IndexNotReadyError, hybrid_retrieve, load_search_index, reciprocal_rank_fusion,
)


def titles(recipes):
    return [r["title"] for r in recipes]


# ── Search ────────────────────────────────────────────────────
def test_index_skips_hindi_and_short_recipes(index):
    assert len(index.df) == 10
    assert "Boil the dal. Fry" in index.df.iloc[0]["directions"]


def test_search_finds_the_right_recipe(index):
    assert titles(hybrid_retrieve("chickpea curry", index))[0] == "Chana Masala"


def test_bm25_ignores_recipes_with_no_match(index):
    assert query_bm25(index.bm25, "zzzz") == []


def test_rank_fusion():
    assert reciprocal_rank_fusion([[1, 2, 3], [2, 4]])[0] == 2


def test_exclusions_and_diets_are_respected(index):
    assert "Egg Bhurji" not in titles(hybrid_retrieve("onion", index, exclusions=["egg"], top_k=10))
    vegan = titles(hybrid_retrieve("curry", index, diets=["vegan"], top_k=10))
    assert "Spinach Soup" in vegan  # made with coconut milk
    assert not {"Chicken Curry", "Egg Bhurji", "Paneer Butter Masala", "Fruit Custard"} & set(vegan)


def test_filters_are_never_dropped(index):
    everything = ["toor dal", "tomato", "onion", "potato", "rice", "spinach", "wheat", "atta", "milk"]
    assert hybrid_retrieve("dinner", index, exclusions=everything) == []


def test_missing_or_mismatched_index_is_explained(index, tmp_path):
    moved = tmp_path / "bm25.pkl"
    shutil.move(BM25_INDEX_PATH, moved)
    try:
        with pytest.raises(IndexNotReadyError, match="scripts.build_index"):
            load_search_index()
    finally:
        shutil.move(moved, BM25_INDEX_PATH)

    original = tmp_path / "recipes.parquet"
    shutil.copy(DATAFRAME_PATH, original)
    try:
        index.df.head(3).to_parquet(DATAFRAME_PATH)
        with pytest.raises(IndexNotReadyError, match="do not match"):
            load_search_index()
    finally:
        shutil.copy(original, DATAFRAME_PATH)


# ── Web app ───────────────────────────────────────────────────
def generate(index, text="simple dal", image=None, pantry="", diet="None", appliance="None",
             time="", budget=""):
    return ui.generate(index, text, image, pantry, diet, appliance, time, budget)


def test_generate(index, groq):
    summary, recipe, cost, score, session = generate(
        index, pantry="toor dal, onion", appliance="Stovetop only", time="20 minutes", budget="₹200")
    assert "Toor Dal Tadka" in summary and recipe.startswith("Recipe Name")
    assert "per serving for 4" in cost and "Within your budget" in cost
    assert "time 0.00" in score and "appliance 1.00" in score and "budget 1.00" in score
    assert session["query"] == "simple dal" and session["references"]


def test_hidden_waiting_time_is_shown(index, groq):
    groq.replies = [ui_recipe_with("coconut oil").replace("soak the dal", "soak the dal overnight")]
    score = generate(index, time="1 hour")[3]
    assert "Plan for about 8 h 40 min" in score and "8 h soaking" in score and "time 0.00" in score
    groq.replies = [ui_recipe_with("coconut oil")]
    assert "Plan for" not in generate(index, time="1 hour")[3]


def test_diet_from_the_text_is_enforced_and_scored(index, groq):
    groq.replies = [ui_recipe_with("ghee")]
    summary, _, _, score, _ = generate(index, "vegan dal")
    assert "Check before cooking" in summary and "ghee" in summary and "vegan 0.75" in score


def ui_recipe_with(fat):
    from tests.conftest import GOOD_RECIPE
    return GOOD_RECIPE.replace("coconut oil", fat)


def test_failed_generation_shows_no_recipe_cost_or_score(index, groq):
    groq.replies = [LLMError("Groq rejected the API key.")]
    summary, *rest = generate(index)
    assert "Groq rejected the API key." in summary
    assert rest == ["", "", "", None]


def test_empty_request_and_impossible_filters(index, groq):
    assert "Describe a recipe" in generate(index, "  ")[0]
    text = "dinner without toor dal, tomato, onion, potato, rice, spinach, wheat, atta or milk"
    assert "No recipes match" in generate(index, text)[0]
    assert groq.prompts == []


def test_photo_confidence(index, groq, monkeypatch):
    photo = np.zeros((32, 32, 3), dtype=np.uint8)
    monkeypatch.setattr(ui, "classify_dish", lambda _: ("rajma", 0.91))
    assert "rajma (91% confidence)" in generate(index, "", photo)[0]
    monkeypatch.setattr(ui, "classify_dish", lambda _: ("soup", 0.12))
    assert "could not recognise" in generate(index, "", photo)[0]
    assert "using your notes" in generate(index, "dal", photo)[0]
    monkeypatch.setattr(ui, "classify_dish", lambda _: (None, 0.9))
    assert "could not recognise" in generate(index, "", photo)[0]


@pytest.mark.parametrize("query, ingredient", [
    ("vegan alternative to butter?", "butter"), ("instead of cream?", "cream"),
    ("I don't have cumin", "cumin"), ("substitute for paneer in curry", "paneer"),
    ("ghee substitute", "ghee"), ("onions", "onions"), ("replace the eggs", "eggs"),
    ("gluten-free replacement for maida", "maida"), ("vegan", ""),
])
def test_find_ingredient(query, ingredient):
    assert ui.find_ingredient(query) == ingredient


def test_substitution_tab():
    assert "Coconut milk" in ui.substitute("vegan alternative to milk", 4)
    assert "Enter an ingredient" in ui.substitute("", 4)
    assert "No good substitutes" in ui.substitute("xyzzy", 4)


def test_cost_tab():
    assert "₹80" in ui.cost_only("200 g paneer", 2)
    assert "or more" in ui.cost_only("200 g paneer\ndragonfruit", 2)
    assert "at least one" in ui.cost_only(" \n ", 2)


def test_evaluator_and_metrics_tabs(index, groq):
    assert "No evaluations yet" in ui.show_metrics()
    _, recipe, _, _, session = generate(index)
    assert "Overall" in ui.evaluate(index, recipe, "toor dal", session)
    assert "Average of the last 1" in ui.show_metrics()
    ui.evaluate(index, recipe, "", session)
    assert "Average of the last 1" in ui.show_metrics()  # replaced, not duplicated
    assert "Generate a recipe" in ui.evaluate(index, "", "", session)
    assert "Generate a recipe first" in ui.evaluate(index, recipe, "", None)


def test_outside_text_cannot_add_markup():
    assert "<img" not in ui._md("<img src=x onerror=alert(1)>")
    assert ui._md("a|b *c*") == r"a\|b \*c\*"


def test_app_builds(index):
    assert ui.build_app(index) is not None
    assert os.environ.get("GRADIO_SHARE") is None or not ui.GRADIO_SHARE
