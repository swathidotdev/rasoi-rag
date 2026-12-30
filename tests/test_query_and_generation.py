import json

import pytest
import requests

from generation import groq_client
from generation.groq_client import LLMError, call_groq
from generation.llm import build_prompt, generate_recipe
from generation.recipe_parser import (
    parse_minutes, parse_recipe, total_minutes, waiting_times,
)
from retrieval import query_expander
from retrieval.query_expander import optimize_query
from tests.conftest import GOOD_RECIPE

REFERENCES = [{"title": "Dal", "ingredients": ["toor dal", "onion"], "directions": "Boil."}]


# ── Query optimisation ────────────────────────────────────────
@pytest.mark.parametrize("query, exclusions", [
    ("no onion or garlic paneer curry", ["onion", "garlic"]),
    ("curry without tomatoes and with rice", ["tomato"]),
    ("pasta with no cream, healthy", ["cream"]),
    ("don't use red chilli, onion and garlic", ["red chili", "onion", "garlic"]),
    ("vegetable rice, no meat", ["meat"]),
    ("nut-free sweets", ["nut"]),
    ("paneer with rice", []),
])
def test_exclusions(query, exclusions):
    assert optimize_query(query)["exclusions"] == exclusions


def test_excluded_words_are_not_searched_for():
    words = optimize_query("no onion or garlic paneer curry")["optimized_query"].split()
    assert "paneer" in words and "garlic" not in words


def test_diets_in_query():
    assert optimize_query("vegan gluten-free dessert")["diets"] == ["vegan", "gluten_free"]
    assert optimize_query("soup, no dairy")["diets"] == ["dairy_free"]


@pytest.mark.parametrize("reply", [
    "[]", "not json", '{"keywords": ["a"], "exclusions": "egg", "diet": "null", "cuisine": 5}',
])
def test_odd_llm_replies_fall_back_to_rules(monkeypatch, reply):
    monkeypatch.setattr(query_expander, "has_api_key", lambda: True)
    monkeypatch.setattr(query_expander, "call_groq", lambda *a, **k: reply)
    result = optimize_query("vegan cake, no chocolate")
    assert result["diets"] == ["vegan"] and result["exclusions"] == ["chocolate"]
    assert "cake" in result["optimized_query"]


def test_llm_reply_is_used(monkeypatch):
    reply = json.dumps({"keywords": "chickpea curry", "exclusions": ["Cream"], "diet": "vegan"})
    monkeypatch.setattr(query_expander, "has_api_key", lambda: True)
    monkeypatch.setattr(query_expander, "call_groq", lambda *a, **k: f"```json\n{reply}\n```")
    result = optimize_query("something hearty")
    assert result["optimized_query"].startswith("chickpea curry")
    assert result["exclusions"] == ["cream"] and result["diets"] == ["vegan"]


# ── Recipe parsing ────────────────────────────────────────────
def test_parse_plain_recipe():
    recipe = parse_recipe(GOOD_RECIPE)
    assert len(recipe.ingredients) == 5 and len(recipe.steps) == 4
    assert recipe.minutes == 40 and recipe.servings == 4


def test_parse_markdown_recipe():
    recipe = parse_recipe(
        "## Dal\n**Ingredients (serves 4):**\n* 1 cup dal\n**For the tadka:**\n* 1 tsp ghee\n\n"
        "### Method\n**1.** Boil the dal\nStep 2: Add ghee\n\n**Total Time:** 1 hour 10 minutes\n**Servings:** 3"
    )
    assert recipe.ingredients == ["1 cup dal", "1 tsp ghee"]
    assert recipe.steps == ["Boil the dal", "Add ghee"]
    assert recipe.minutes == 70 and recipe.servings == 3


@pytest.mark.parametrize("text, minutes", [
    ("30 minutes", 30), ("under 1 hour", 60), ("1 1/2 hours", 90), ("30-40 min", 40),
    ("10 min prep + 25 min cook", 35), ("Prep 10 min, cook 20 min, total 30 min", 30),
    ("45", 45), ("", None), ("quick", None),
])
def test_parse_minutes(text, minutes):
    assert parse_minutes(text) == minutes


@pytest.mark.parametrize("step, expected", [
    ("Let the batter ferment at room temperature for 12 hours", {"fermenting": 720}),
    ("Marinate the chicken with curd, salt and spices for 30 minutes", {"marinating": 30}),
    ("Soak the rice for 4-6 hours, then cook for 20 minutes", {"soaking": 360}),
    ("Refrigerate overnight", {"chilling": 480}),
    ("Rest the dough for half an hour", {"resting": 30}),
    ("Leave for 2 hours to rise", {"rising": 120}),
    ("Soak for 1 hour 30 minutes", {"soaking": 90}),
    ("Add the rest of the spices and cook for 10 minutes", {}),
    ("Add the chilli and fry for 2 minutes", {}),
    ("Drain the soaked dal", {}),
    ("Pressure cook the soaked chana for 25 minutes", {}),
    ("Set aside covered to ferment for 20 minutes", {"fermenting": 20}),
    ("Marinate the mutton with curd and leave it aside for 1 hour", {"resting": 60}),
    ("Soak for 2 hours, grind, and ferment for 8 hours", {"soaking": 120, "fermenting": 480}),
])
def test_waiting_times(step, expected):
    assert waiting_times([step]) == expected


def test_waiting_in_ingredients_counts_once():
    assert waiting_times(["Soak the dal for 4 hours"], ["1 cup rice (soaked overnight)"]) == {"soaking": 480}


def test_total_minutes():
    assert total_minutes(60, {"soaking": 480, "fermenting": 720}) == 1260
    assert total_minutes(60, {"marinating": 30}) == 60  # may already be included
    assert total_minutes(45, {}) == 45
    assert total_minutes(None, {"soaking": 60}) == 60
    assert total_minutes(None, {}) is None


# ── Generation ────────────────────────────────────────────────
def test_prompt_lists_every_constraint():
    prompt = build_prompt("dal", REFERENCES, {
        "ingredients": ["dal"], "diets": ["halal"], "exclusions": ["garlic"],
        "appliance": "Oven", "time": "30 minutes", "budget": "₹200",
    })
    for text in ("toor dal, onion", "halal", "Do not use: garlic", "Oven", "30 minutes", "₹200"):
        assert text in prompt


def test_rule_breaking_recipe_is_retried(groq):
    groq.replies = [GOOD_RECIPE.replace("coconut oil", "ghee"), GOOD_RECIPE]
    recipe = generate_recipe("dal", REFERENCES, {"diets": ["vegan"]})
    assert recipe.problems == [] and len(groq.prompts) == 2 and "ghee" in groq.prompts[1]


def test_recipe_still_breaking_rules_is_flagged(groq):
    groq.replies = [GOOD_RECIPE.replace("coconut oil", "ghee")]
    assert generate_recipe("dal", REFERENCES, {"diets": ["vegan"]}).problems == ["1 tbsp ghee"]


def test_unreadable_reply_is_an_error(groq):
    groq.replies = ["Sorry, I cannot help with that."]
    with pytest.raises(LLMError):
        generate_recipe("dal", REFERENCES)


# ── Groq client ───────────────────────────────────────────────
class Reply:
    def __init__(self, status=200, body=None, text="", headers=None):
        self.headers = headers or {}
        self.status_code, self.ok, self._body, self.text = status, status < 400, body, text

    def json(self):
        return self._body


def _answer(content, reason="stop"):
    return Reply(body={"choices": [{"message": {"content": content}, "finish_reason": reason}]})


@pytest.mark.parametrize("reply, message", [
    (Reply(401), "rejected the API key"), (Reply(429), "rate limit"), (Reply(503), "HTTP 503"),
    (Reply(404, text="model not found"), "GROQ_MODEL"), (Reply(body={}), "unexpected format"),
    (_answer(""), "empty"), (_answer("half", "length"), "cut off"),
    (requests.exceptions.Timeout(), "too long"), (requests.exceptions.ConnectionError(), "internet"),
])
def test_groq_failures_are_errors(monkeypatch, reply, message):
    def post(*_, **__):
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(groq_client.requests, "post", post)
    with pytest.raises(LLMError, match=message):
        call_groq([], 10, 0)


def test_rate_limit_waits_then_retries(monkeypatch):
    replies = [Reply(429, headers={"retry-after": "7"}), _answer("done")]
    waits = []
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(groq_client.requests, "post", lambda *a, **k: replies.pop(0))
    monkeypatch.setattr(groq_client.time, "sleep", waits.append)
    assert call_groq([], 10, 0, max_wait=30) == "done"
    assert waits == [7]


def test_rate_limit_longer_than_we_will_wait(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(groq_client.requests, "post",
                        lambda *a, **k: Reply(429, headers={"retry-after": "600"}))
    with pytest.raises(LLMError, match="600 seconds"):
        call_groq([], 10, 0, max_wait=30)


def test_groq_success_and_missing_key(monkeypatch):
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        call_groq([], 10, 0)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(groq_client.requests, "post", lambda *a, **k: _answer(" hi "))
    assert call_groq([], 10, 0) == "hi"
