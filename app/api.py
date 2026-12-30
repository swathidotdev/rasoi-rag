"""REST API for substitution, scoring and cost. Needs no recipe index or API key.

Usage: python -m app.api
"""
import logging

from config import API_PORT

from flask import Flask, jsonify, request

from enrichment.cost_estimator import estimate_cost
from enrichment.recipe_scorer import score_recipe
from enrichment.service import analyse_recipe
from enrichment.substitution_model import get_substitutes

log = logging.getLogger(__name__)


class BadRequest(ValueError):
    """The request body is missing something or has the wrong type."""


def _is_text_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) and v.strip() for v in value)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


_CHECKS = {
    "text": (lambda v: isinstance(v, str) and v.strip(), "a non-empty string"),
    "texts": (_is_text_list, "a list of non-empty strings"),
    "filled_texts": (lambda v: _is_text_list(v) and v, "a non-empty list of strings"),
    "count": (lambda v: _is_number(v) and isinstance(v, int) and 1 <= v <= 100,
              "a whole number from 1 to 100"),
    "positive": (lambda v: _is_number(v) and v > 0, "a number above 0"),
}

_RECIPE_FIELDS = {
    "recipe_steps": "filled_texts",
    "recipe_ingredients": "filled_texts",
}
_OPTIONAL_FIELDS = {
    "available_ingredients": "texts",
    "dietary_restrictions": "texts",
    "available_appliances": "texts",
    "max_time_minutes": "positive",
    "estimated_time_minutes": "positive",
    "max_budget": "positive",
}


def _read(required: dict, optional: dict) -> dict:
    """Return the validated fields that were sent. Raises BadRequest otherwise."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise BadRequest("The request body must be a JSON object.")
    values = {}
    for name, kind in {**required, **optional}.items():
        if body.get(name) is None:
            if name in required:
                raise BadRequest(f"'{name}' is required.")
            continue
        check, description = _CHECKS[kind]
        if not check(body[name]):
            raise BadRequest(f"'{name}' must be {description}.")
        values[name] = body[name]
    return values


def create_app() -> Flask:
    app = Flask(__name__)
    app.json.ensure_ascii = False

    @app.errorhandler(BadRequest)
    def bad_request(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(500)
    def server_error(error):
        log.error("Unhandled API error", exc_info=getattr(error, "original_exception", error))
        return jsonify(error="Something went wrong on the server."), 500

    @app.get("/")
    def health():
        return jsonify(status="running", routes=["/substitute", "/score", "/cost", "/pipeline"])

    @app.post("/substitute")
    def substitute():
        """{"ingredient": "butter", "top_k": 5, "dietary_restrictions": ["vegan"]}"""
        data = _read({"ingredient": "text"}, {"top_k": "count", "dietary_restrictions": "texts"})
        return jsonify(ingredient=data["ingredient"], substitutes=get_substitutes(**data))

    @app.post("/score")
    def score():
        """{"recipe_steps": [...], "recipe_ingredients": [...]} plus pantry and limits."""
        return jsonify(score_recipe(**_read(_RECIPE_FIELDS, _OPTIONAL_FIELDS)))

    @app.post("/cost")
    def cost():
        """{"ingredients": ["200 g paneer", "2 onions"], "servings": 2}"""
        data = _read({"ingredients": "filled_texts"}, {"servings": "count"})
        return jsonify(estimate_cost(data["ingredients"], data.get("servings", 2)))

    @app.post("/pipeline")
    def pipeline():
        """Cost, score, missing ingredients and substitutes in one call."""
        optional = {**_OPTIONAL_FIELDS, "servings": "count", "top_k_substitutes": "count"}
        return jsonify(analyse_recipe(**_read(_RECIPE_FIELDS, optional)))

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_app().run(port=API_PORT)
