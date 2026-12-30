"""The single source of truth for dietary rules.

Matching is done on whole words, so "eggplant" is not egg and "butternut" is
not butter. Plant-based look-alikes such as "coconut milk" or "rice flour" are
removed from the text before matching.
"""
import re

MEAT = [
    "meat", "chicken", "mutton", "lamb", "goat", "beef", "pork", "bacon", "ham",
    "turkey", "duck", "veal", "sausage", "salami", "pepperoni", "keema", "kheema",
    "prosciutto", "chorizo", "lard", "liver", "quail",
]
SEAFOOD = [
    "fish", "prawn", "shrimp", "crab", "lobster", "squid", "calamari", "seafood",
    "salmon", "tuna", "anchovy", "anchovies", "sardine", "mackerel", "pomfret",
    "surmai", "rohu", "hilsa", "bhetki", "basa", "cod", "tilapia", "clam", "mussel",
    "oyster", "oyster sauce", "worcestershire",
]
EGG = ["egg", "omelette", "omelet", "mayonnaise", "mayo"]
DAIRY = [
    "milk", "curd", "yogurt", "yoghurt", "dahi", "paneer", "ghee", "butter",
    "cream", "khoya", "khoa", "mawa", "condensed milk", "buttermilk", "cheese",
    "whey", "malai", "rabri", "mozzarella", "parmesan", "cheddar", "feta",
    "ricotta", "mascarpone",
]
GLUTEN = [
    "wheat", "atta", "maida", "sooji", "suji", "rava", "semolina", "bread",
    "breadcrumb", "barley", "rye", "flour", "pasta", "spaghetti", "macaroni",
    "penne", "fettuccine", "lasagna", "noodle", "couscous", "bulgur", "dalia",
    "seitan", "soy sauce", "soya sauce", "roti", "chapati", "naan", "paratha", "pav",
    "bun", "vermicelli", "seviyan", "tortilla", "biscuit", "cracker", "phyllo",
    "puff pastry", "malt",
]
ROOTS_AND_ALLIUMS = [
    "onion", "shallot", "leek", "scallion", "chive", "garlic", "potato", "aloo",
    "carrot", "radish", "beetroot", "turnip", "yam", "taro", "colocasia", "ginger",
]
ALCOHOL = [
    "wine", "beer", "rum", "brandy", "vodka", "whisky", "whiskey", "sherry",
    "mirin", "sake", "liqueur", "alcohol", "tequila", "champagne",
]
PORK = ["pork", "bacon", "ham", "lard", "prosciutto", "pepperoni", "salami", "chorizo"]
SUGARS = [
    "sugar", "jaggery", "honey", "white rice", "maida", "potato", "condensed milk",
    "corn syrup", "glucose", "maple syrup",
]

DIET_RULES = {
    "vegan":       MEAT + SEAFOOD + EGG + DAIRY + ["honey", "gelatin", "gelatine"],
    "vegetarian":  MEAT + SEAFOOD + EGG + ["gelatin", "gelatine"],
    "jain":        MEAT + SEAFOOD + EGG + ROOTS_AND_ALLIUMS + ["honey", "gelatin", "gelatine"],
    "gluten_free": GLUTEN,
    "dairy_free":  DAIRY,
    "halal":       PORK + ALCOHOL + ["gelatin", "gelatine", "blood"],
    "diabetic":    SUGARS,
}

_DIET_ALIASES = {
    "vegan": "vegan", "plant based": "vegan",
    "vegetarian": "vegetarian",
    "jain": "jain",
    "gluten free": "gluten_free",
    "dairy free": "dairy_free",
    "halal": "halal",
    "diabetic": "diabetic", "diabetic friendly": "diabetic",
}

_PLANT = r"(?:vegan|vegetarian|veggie|plant based|mock|meatless|soy|soya|tofu)"
_NUTTY = (r"(?:vegan|plant based|dairy free|non dairy|almond|badam|coconut|soy|soya|oat|rice|"
          r"cashew|peanut|walnut|hazelnut|pistachio|nut|cocoa|shea)")
_GF_GRAIN = (r"(?:rice|gram|chickpea|besan|corn|maize|makki|ragi|jowar|bajra|almond|coconut|"
             r"tapioca|potato|soy|soya|buckwheat|kuttu|millet|singhara|water chestnut|amaranth|"
             r"rajgira|arrowroot|sorghum|oat|quinoa|cassava|lentil|urad dal|moong dal|sattu|"
             r"sabudana|banana|finger millet)")

# Phrases that contain a banned word but are fine: (words protected, diet the
# exception is limited to or None for all, pattern).
_SAFE_PHRASES = [
    (set(MEAT) | set(SEAFOOD), None,
     rf"(?<!non )\b{_PLANT} (?:\w+ )?(?:{'|'.join(MEAT + SEAFOOD)})s?\b|\bcoconut meat\b"
     r"|\boyster mushrooms?\b|\bturkey berr(?:y|ies)\b|\bgoats? (?:cheese|milk)\b"),
    (set(EGG), None,
     r"\begg plants?\b|\begg (?:replacer|substitute)s?\b|\b(?:flax|chia|vegan) eggs?\b"
     r"|\b(?:eggless|vegan) (?:mayonnaise|mayo|omelette|omelet)\b"),
    (set(DAIRY), None,
     rf"\b{_NUTTY} (?:based )?(?:{'|'.join(DAIRY)})s?\b"
     r"|\bcream of tartar\b|\bbutter (?:bean|lettuce)s?\b"),
    (set(GLUTEN), None,
     rf"\b{_GF_GRAIN} (?:flour|noodle|pasta|vermicelli|tortilla|bread|roti|cracker)s?\b"
     r"|\bglass noodles?\b|\b(?:kuttu|singhara|rajgira|sama|makki) (?:ka |ki )?(?:atta|flour|roti)\b"),
    (set(PORK), "halal",
     r"\b(?:turkey|chicken|beef|lamb|halal) (?:bacon|ham|salami|pepperoni)s?\b"),
    (set(ALCOHOL), None,
     r"\b(?:wine|sherry|rice wine) vinegar\b|\bnon alcoholic \w+\b|\b(?:ginger|root) beer\b"),
    ({"gelatin", "gelatine"}, None, r"\b(?:vegan|vegetarian) gelatine?\b"),
    ({"gelatin", "gelatine"}, "halal", r"\bhalal gelatine?\b"),
    ({"ginger"}, None, r"\b(?:dry|dried) ginger(?: powder)?\b|\bginger powder\b"),
    ({"potato"}, "diabetic", r"\bsweet potato(?:es)?\b"),
    ({"sugar"}, None, r"\bsugar snap\b"),
]

_FREE = {
    "gluten": set(GLUTEN), "wheat": set(GLUTEN), "dairy": set(DAIRY),
    "lactose": set(DAIRY), "egg": set(EGG), "sugar": {"sugar"}, "alcohol": set(ALCOHOL),
}


def normalize_text(text: str) -> str:
    """Lowercase and turn punctuation into spaces. Separators become '|'."""
    text = str(text).lower()
    text = re.sub(r"[,;/\n()]", " | ", text)
    text = re.sub(r"[^\w|]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _word_pattern(term: str) -> str:
    return rf"\b{re.escape(term)}(?:s|es)?\b"


def _strip_safe(text: str, term: str, restriction: str | None = None) -> str:
    """Remove phrases in which `term` does not mean the banned ingredient."""
    for words, only_for, pattern in _SAFE_PHRASES:
        if term in words and only_for in (None, restriction):
            text = re.sub(pattern, " ", text)
    for label, words in _FREE.items():
        if term in words:
            # "gluten free bread", "egg free mayonnaise"
            text = re.sub(rf"\b{label} free(?: \w+){{0,3}}", " ", text)
    return text


def contains_term(text: str, term: str, restriction: str | None = None) -> bool:
    """True if `term` appears in `text` as a real ingredient."""
    term = normalize_text(term)
    if not term:
        return False
    cleaned = _strip_safe(normalize_text(text), term, restriction)
    return re.search(_word_pattern(term), cleaned) is not None


def normalize_diets(diets) -> list[str]:
    """Map labels such as "Gluten-free" to rule names. Unknown labels are dropped."""
    if not diets:
        return []
    if isinstance(diets, str):
        diets = [diets]
    result = []
    for diet in diets:
        key = re.sub(r"[\s_-]+", " ", str(diet).strip().lower())
        name = _DIET_ALIASES.get(key)
        if name and name not in result:
            result.append(name)
    return result


def detect_diets(text: str) -> list[str]:
    """Find diets named in free text. "non-vegetarian" is not vegetarian."""
    cleaned = normalize_text(text)
    found = []
    for alias, name in _DIET_ALIASES.items():
        if re.search(rf"(?<!non )(?<!not )\b{alias}\b", cleaned) and name not in found:
            found.append(name)
    return found


def violating_terms(ingredient: str, diets) -> list[str]:
    """Banned words found in one ingredient line."""
    found = []
    for diet in normalize_diets(diets):
        for term in DIET_RULES[diet]:
            if term not in found and contains_term(ingredient, term, diet):
                found.append(term)
    return found


def find_violations(ingredients, diets) -> list[str]:
    """Return the ingredient lines that break any of the given diets."""
    if isinstance(ingredients, str):
        ingredients = [ingredients]
    return [ing for ing in ingredients if violating_terms(ing, diets)]


# Words people use to exclude a whole group ("no meat", "without nuts").
EXCLUSION_GROUPS = {
    "meat": MEAT, "seafood": SEAFOOD, "fish": SEAFOOD, "dairy": DAIRY,
    "gluten": GLUTEN, "alcohol": ALCOHOL, "egg": EGG,
    "nut": ["nut", "cashew", "almond", "peanut", "groundnut", "walnut", "pistachio",
            "hazelnut", "pecan"],
}


def find_excluded(ingredients, exclusions) -> list[str]:
    """Return the ingredient lines containing something the user ruled out."""
    if isinstance(ingredients, str):
        ingredients = [ingredients]
    terms = []
    for exclusion in exclusions or []:
        terms.extend(EXCLUSION_GROUPS.get(exclusion, [exclusion]))
    return [ing for ing in ingredients if any(contains_term(ing, t) for t in terms)]
