"""Turn a natural-language request into search keywords, exclusions and diets.

Groq is used when a key is set. Rules handle everything on their own otherwise,
and always double-check exclusions and diets.
"""
import json
import logging
import re

from enrichment.cost_estimator import PRICE_DB
from enrichment.data.indian_ingredients import INDIAN_INGREDIENTS
from enrichment.data.indian_substitutes_kb import INDIAN_SUBSTITUTES_KB
from enrichment.diet_rules import (
    DIET_RULES, EXCLUSION_GROUPS, detect_diets, normalize_diets,
)
from enrichment.ingredient_parser import canonical_name, singular
from generation.groq_client import LLMError, call_groq, has_api_key

log = logging.getLogger(__name__)

_STOPWORDS = {
    "i", "want", "to", "make", "a", "an", "the", "and", "or", "but",
    "it", "should", "be", "can", "you", "give", "me", "some", "any",
    "please", "help", "with", "for", "of", "in", "is", "are", "do",
    "have", "has", "get", "my", "we", "us", "how", "what", "which",
    "something", "anything", "ideas", "idea", "recipe", "dish", "meal",
    "food", "cook", "cooking", "prepare", "need", "like", "would",
    "could", "also", "just", "really", "very", "quite", "that", "this",
    "use", "add", "using", "minutes", "minute", "mins", "hour", "under", "healthy",
    "good", "nice", "great", "quick", "easy", "simple", "best", "try",
}

_CUISINE_KEYWORDS = [
    "indian", "italian", "mexican", "chinese", "thai", "french",
    "japanese", "korean", "mediterranean", "american", "greek"
]

# Extra words a recipe might use for the same thing.
_FOOD_SYNONYMS = {
    "cake":      ["pastry", "torte", "gateau", "loaf"],
    "cookie":    ["biscuit", "shortbread"],
    "bread":     ["loaf", "roll", "bun"],
    "pasta":     ["noodles", "spaghetti", "penne", "fettuccine"],
    "chicken":   ["poultry", "hen"],
    "potato":    ["spud", "aloo"],
    "tomato":    ["tamatar"],
    "spinach":   ["palak"],
    "lentil":    ["dal", "dhal"],
    "rice":      ["pilaf", "pulao", "biryani"],
    "yogurt":    ["curd", "dahi"],
    "flatbread": ["roti", "chapati", "naan", "paratha"],
    "pancake":   ["crepe", "dosa"],
    "stew":      ["curry", "gravy", "braise"],
    "salad":     ["slaw", "raita"],
    "soup":      ["broth", "chowder", "bisque", "rasam"],
    "fry":       ["saute", "stir-fry", "toss"],
    "moist":     ["tender", "soft", "fluffy"],
    "crispy":    ["crunchy", "golden", "crisp"],
}

# Everything we recognise as food, used to read lists such as "no onion or garlic".
_KNOWN_FOODS = {
    canonical_name(name)
    for name in [*PRICE_DB, *INDIAN_INGREDIENTS, *INDIAN_SUBSTITUTES_KB, *EXCLUSION_GROUPS,
                 *(term for terms in DIET_RULES.values() for term in terms)]
}

_NEGATION = re.compile(
    r"\b(?:no|without|avoid(?:ing)?|exclud(?:e|ing)|minus|skip(?:ping)?|allergic to|"
    r"(?:do not|don'?t|not) (?:use|add|want|include|like|have)(?: any)?)\s+"
)
# Words that end a list of excluded ingredients.
_LIST_END = re.compile(
    r"[.;!?]|\b(?:but|with|that|which|under|for|please|in|on|recipe|dish|because|so|is|made)\b"
)


def _match_food(phrase: str) -> tuple[str, int] | None:
    """Longest known food at the start of a phrase, and how many words it used.

    "red chili sauce" -> ("red chili", 2)
    """
    words = phrase.split()
    for size in range(min(3, len(words)), 0, -1):
        name = canonical_name(" ".join(words[:size]))
        if name in _KNOWN_FOODS:
            return name, size
    return None


def _split_negations(query: str) -> tuple[list[str], str]:
    """Return (excluded ingredients, query with the negated parts removed)."""
    text = query.lower().replace("’", "'")
    exclusions, kept, position = [], [], 0

    for match in _NEGATION.finditer(text):
        if match.start() < position:
            continue
        kept.append(text[position:match.start()])
        end = _LIST_END.search(text, match.end())
        stop = end.start() if end else len(text)
        position = match.end()

        # Read "a, b or c" one item at a time.
        first = True
        while position < stop:
            item = re.match(
                r"\s*(?:(?:,|&|/|\bor\b|\band\b|\bnor\b)\s*)*(?:(?:any|the|no|added|extra|much|too)\s+)*",
                text[position:stop],
            )
            separated = re.search(r",|&|/|\b(?:or|and|nor)\b", item.group())
            if not first and not separated:
                break  # "garlic paneer curry": the rest is the dish
            start = position + item.end()
            phrase = re.split(r"[,&/]|\b(?:or|and|nor)\b", text[start:stop])[0]
            found = _match_food(phrase)
            if found is None and first and phrase.split() and phrase.split()[0] not in _STOPWORDS:
                # The first word after "no" is excluded even if we do not know it.
                found = singular(phrase.split()[0]), 1
            if found is None:
                break  # "no cream, healthy": the list is over
            name, size = found
            exclusions.append(name)
            position = start + re.match(rf"\s*(?:\S+\s*){{{size}}}", phrase).end()
            first = False
    kept.append(text[position:])
    remaining = " ".join(kept)

    # "nut-free", "eggless"
    for word in re.findall(r"\b([a-z]+)[-\s]free\b", remaining):
        if canonical_name(word) in _KNOWN_FOODS and word not in {"gluten", "dairy"}:
            exclusions.append(canonical_name(word))
    if re.search(r"\beggless\b", remaining):
        exclusions.append("egg")
    remaining = re.sub(r"\b[a-z]+[-\s]free\b", " ", remaining)
    return list(dict.fromkeys(exclusions)), remaining


def _rule_based(query: str) -> dict:
    exclusions, remaining = _split_negations(query)
    diets = detect_diets(query)
    # "no gluten" and "no dairy" are diets, so use the full rule for them.
    for word, diet in (("gluten", "gluten_free"), ("dairy", "dairy_free")):
        if word in exclusions:
            exclusions.remove(word)
            diets = normalize_diets([*diets, diet])
    words = re.findall(r"[a-z]+", remaining)
    keywords = list(dict.fromkeys(w for w in words if w not in _STOPWORDS and len(w) > 2))
    return {
        "keywords": keywords,
        "exclusions": exclusions,
        "diets": diets,
        "cuisine": next((c for c in _CUISINE_KEYWORDS if c in words), None),
    }


_PROMPT = """You prepare search queries for a recipe search engine.
Read the user's request and return ONLY a JSON object with these keys:
  "keywords": string of 2-5 search words (dish, main ingredients, cuisine), no filler
  "exclusions": list of ingredients the user said NOT to use, [] if none
  "diet": one of vegan, vegetarian, jain, gluten_free, dairy_free, halal, or null
  "cuisine": string or null
Only report a diet, cuisine or exclusion the user actually stated.

Request: {query}"""


def _llm_optimize(query: str) -> dict:
    """Ask the model, and keep only values of the right type."""
    try:
        reply = call_groq(
            [{"role": "user", "content": _PROMPT.format(query=query)}],
            max_tokens=500, temperature=0.0, timeout=30,
        )
        data = json.loads(re.search(r"\{.*\}", reply, re.DOTALL).group())
    except (LLMError, ValueError, AttributeError) as error:
        log.warning("Query optimisation fell back to rules: %s", error)
        return {}

    keywords = data.get("keywords")
    exclusions = data.get("exclusions")
    cuisine = data.get("cuisine")
    return {
        "keywords": re.findall(r"[a-z]+", keywords.lower()) if isinstance(keywords, str) else [],
        "exclusions": [canonical_name(e) for e in exclusions if isinstance(e, str)]
        if isinstance(exclusions, list) else [],
        "diets": normalize_diets(data["diet"]) if isinstance(data.get("diet"), str) else [],
        "cuisine": cuisine.lower() if isinstance(cuisine, str) and cuisine.lower() != "null" else None,
    }


def optimize_query(query: str) -> dict:
    """Return search keywords, exclusions, diets and cuisine for a request.

    {"optimized_query": "cake pastry torte", "original_query": "a cake, no chocolate",
     "exclusions": ["chocolate"], "diets": [], "cuisine": None, "method": "rules"}
    """
    rules = _rule_based(query)
    llm = _llm_optimize(query) if has_api_key() else {}

    exclusions = [e for e in dict.fromkeys([*rules["exclusions"], *llm.get("exclusions", [])]) if e]
    blocked = {word for exclusion in exclusions for word in exclusion.split()}
    keywords = [w for w in (llm.get("keywords") or rules["keywords"]) if singular(w) not in blocked]

    expanded = list(keywords)
    for word in keywords:
        expanded += _FOOD_SYNONYMS.get(singular(word), _FOOD_SYNONYMS.get(word, []))[:2]

    return {
        "optimized_query": " ".join(dict.fromkeys(expanded)) or "recipe",
        "original_query": query,
        "exclusions": exclusions,
        "diets": normalize_diets([*rules["diets"], *llm.get("diets", [])]),
        "cuisine": llm.get("cuisine") or rules["cuisine"],
        "method": "llm" if llm else "rules",
    }
