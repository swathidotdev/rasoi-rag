"""Turn lines like "1 1/2 cups Basmati rice - soaked" into quantity, unit and name."""
import re
from dataclasses import dataclass

_UNICODE_FRACTIONS = {
    "½": "1/2", "¼": "1/4", "¾": "3/4", "⅓": "1/3", "⅔": "2/3", "⅛": "1/8",
}

_UNITS = {
    "g": ["g", "gm", "gms", "gram", "grams", "gr"],
    "kg": ["kg", "kgs", "kilo", "kilos", "kilogram", "kilograms"],
    "ml": ["ml", "millilitre", "millilitres", "milliliter", "milliliters"],
    "l": ["l", "ltr", "litre", "litres", "liter", "liters"],
    "oz": ["oz", "ounce", "ounces"],
    "lb": ["lb", "lbs", "pound", "pounds"],
    "tsp": ["tsp", "tsps", "teaspoon", "teaspoons"],
    "tbsp": ["tbsp", "tbsps", "tablespoon", "tablespoons"],
    "cup": ["cup", "cups"],
    "glass": ["glass", "glasses"],
    "piece": ["piece", "pieces", "pcs", "pc", "nos", "no", "whole", "number"],
    "pinch": ["pinch", "pinches", "dash"],
    "inch": ["inch", "inches"],
    "slice": ["slice", "slices"],
    "bunch": ["bunch", "bunches", "bundle"],
    "strand": ["strand", "strands"],
    "sprig": ["sprig", "sprigs", "stalk", "stalks"],
    "handful": ["handful", "handfuls"],
    "can": ["can", "cans", "tin", "tins", "packet", "packets", "pack", "pkt"],
    "stick": ["stick", "sticks"],
}
_UNIT_LOOKUP = {word: unit for unit, words in _UNITS.items() for word in words}

# Descriptions that say nothing about what to buy.
_DESCRIPTORS = set("""
fresh freshly finely roughly thinly thickly coarsely chopped diced sliced slit grated
shredded minced crushed ground peeled boiled cooked soaked washed cleaned roasted toasted
melted softened large small medium big ripe optional required needed taste garnish as per
to for of the a an and few some about approx approximately cut into cubes cubed pieces
pureed mashed beaten sifted warm hot cold lukewarm organic homemade deseeded halved
quartered julienned heaped level raw tender whole
""".split())
# ...except where the word is part of the ingredient's real name.
_KEEP_PHRASES = ["raw banana", "raw jackfruit", "raw mango", "raw papaya", "whole wheat"]

# Regional or alternative names mapped to the names used in the price list and
# substitution data. Applied to singular, whole words, longest first.
_ALIASES = {
    "red chili powder": "red chili", "chili powder": "red chili",
    "dry red chili": "red chili", "dried red chili": "red chili",
    "haldi": "turmeric", "jeera": "cumin", "dhania": "coriander", "hing": "asafoetida",
    "methi seed": "fenugreek", "methi": "fenugreek", "ajwain": "carom seed",
    "saunf": "fennel seed", "rai": "mustard seed", "elaichi": "cardamom",
    "laung": "clove", "kesar": "saffron", "amchur": "dry mango powder",
    "til": "sesame seed", "imli": "tamarind", "kadi patta": "curry leaf",
    "cilantro": "coriander leaf", "scallion": "spring onion",
    "all purpose flour": "maida", "plain flour": "maida", "refined flour": "maida",
    "whole wheat flour": "atta", "wheat flour": "atta", "gram flour": "besan",
    "chickpea flour": "besan", "semolina": "sooji", "suji": "sooji", "rava": "sooji",
    "cornflour": "corn flour", "corn starch": "corn flour", "cornstarch": "corn flour",
    "garbanzo bean": "chickpea", "kabuli chana": "chickpea", "chole": "chickpea",
    "kidney bean": "rajma", "bhindi": "okra", "lady finger": "okra", "ladyfinger": "okra",
    "aloo": "potato", "palak": "spinach", "gobi": "cauliflower", "baingan": "eggplant",
    "aubergine": "eggplant", "brinjal": "eggplant", "matar": "pea", "gajar": "carrot",
    "dahi": "curd", "yoghurt": "yogurt", "makhan": "butter", "doodh": "milk",
    "khoa": "khoya", "mawa": "khoya", "arhar dal": "toor dal", "tur dal": "toor dal",
    "red lentil": "masoor dal", "bell pepper": "capsicum", "shrimp": "prawn",
    "chicken breast": "chicken", "chicken thigh": "chicken", "lamb": "mutton",
    "badam": "almond", "kaddu": "pumpkin", "kalonji": "nigella seed", "long": "clove",
    "mooli": "radish", "karela": "bitter gourd", "kala chana": "chickpea",
    "asafetida": "asafoetida", "black eyed bean": "black eyed pea",
    "gur": "jaggery", "groundnut": "peanut", "green bean": "french bean",
    "vegetable oil": "refined oil", "cooking oil": "refined oil",
    "gingelly oil": "sesame oil", "peanut oil": "groundnut oil",
    "coriander powder": "coriander", "turmeric powder": "turmeric",
    "cumin powder": "cumin", "cumin seed": "cumin", "coriander seed": "coriander",
    "black pepper powder": "black pepper", "pepper powder": "black pepper",
    "peppercorn": "black pepper", "black black pepper": "black pepper",
    "cinnamon stick": "cinnamon", "bay leave": "bay leaf",
}
# Applied only when the whole name is this one word.
_WHOLE_NAME_ALIASES = {
    "chili": "red chili", "pepper": "black pepper", "flour": "maida", "dal": "toor dal",
    "mustard": "mustard seed", "sesame": "sesame seed", "fennel": "fennel seed",
}
_KEEP_FINAL_S = {"asparagus", "hummus", "couscous", "molasses", "swiss", "citrus"}


@dataclass
class ParsedIngredient:
    raw: str
    quantity: float | None
    unit: str | None
    name: str


def singular(word: str) -> str:
    if word in _KEEP_FINAL_S or len(word) <= 3 or word.endswith("ss"):
        return word
    if word.endswith("leaves"):
        return word[:-3] + "f"
    if word in {"chilli", "chillies", "chilies", "chile", "chiles", "chilly", "chilis", "chillis"}:
        return "chili"
    if word.endswith("ies") and len(word) > 4 and word != "cookies":
        return word[:-3] + "y"
    if word.endswith("oes"):
        return word[:-2]
    if word.endswith("s"):
        return word[:-1]
    return word


def _words(text: str) -> list[str]:
    return [singular(w) for w in re.findall(r"[a-z]+", text.lower())]


def canonical_name(text: str) -> str:
    """Reduce an ingredient phrase to a comparable name ("Onions, chopped" -> "onion")."""
    text = str(text).lower()
    text = re.sub(r"\([^)]*\)?", " ", text)          # (haldi), (optional)
    text = re.split(r"\s[-–—]+\s?|[-–—]\s|,|:", text)[0]  # preparation notes
    for phrase in _KEEP_PHRASES:
        text = text.replace(phrase, phrase.replace(" ", "_"))
    words = [w for w in re.findall(r"[a-z_]+", text) if w not in _DESCRIPTORS]
    name = " ".join(singular(w) for part in words for w in part.split("_"))
    for alias in sorted(_ALIASES, key=len, reverse=True):
        name = re.sub(rf"\b{alias}\b", _ALIASES[alias], name)
    return _WHOLE_NAME_ALIASES.get(name, name)


def contains_name(haystack: str, needle: str) -> bool:
    """Whole-word containment of one canonical name in another."""
    return bool(needle) and f" {needle} " in f" {haystack} "


def names_match(a: str, b: str) -> bool:
    """True if two ingredients are the same thing: "red onion" and "onions"."""
    a, b = canonical_name(a), canonical_name(b)
    return contains_name(a, b) or contains_name(b, a)


_NUMBER = r"(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)"


def _to_float(text: str) -> float:
    total = 0.0
    for part in text.split():
        if "/" in part:
            top, bottom = part.split("/")
            total += float(top) / float(bottom) if float(bottom) else 0.0
        else:
            total += float(part)
    return total


def parse_ingredient(text: str) -> ParsedIngredient:
    raw = str(text).strip()
    line = raw.lower()
    for symbol, plain in _UNICODE_FRACTIONS.items():
        line = line.replace(symbol, f" {plain}")
    line = re.sub(r"(\d)\s*/\s*(\d)", r"\1/\2", line.strip())        # "1 / 4"
    line = re.sub(r"^(\d+)\s*-\s*(\d+/\d+)", r"\1 \2", line)          # "1-1/2"
    line = re.sub(r"\bfl\.?\s*oz\b", "oz", line)
    line = re.sub(r"^(?:about|approx\.?|around)\s+", "", line)

    quantity = unit = None
    rest = line
    match = re.match(rf"^({_NUMBER})(?:\s*(?:-|–|to)\s*({_NUMBER}))?\s*", line)
    if match:
        quantity = _to_float(match.group(1))
        if match.group(2):  # a range such as "2-3": use the middle
            quantity = (quantity + _to_float(match.group(2))) / 2
        rest = line[match.end():]
    elif re.match(r"^an?\s", line):
        quantity, rest = 1.0, re.sub(r"^an?\s+", "", line)

    if quantity is not None or re.match(r"^(?:pinch|handful|bunch)\b", rest):
        word = re.match(r"^([a-z]+)\.?(?=\s|$|\()", rest)
        if word and word.group(1) in _UNIT_LOOKUP:
            unit = _UNIT_LOOKUP[word.group(1)]
            rest = rest[word.end():]
            quantity = 1.0 if quantity is None else quantity
        elif re.match(r"^cloves?\s+(?:of\s+)?garlic", rest):
            unit, rest = "piece", re.sub(r"^cloves?\s+", "", rest)

    # "1 can (400 g) tomatoes": trust the printed weight
    if quantity is not None and unit in {None, "can", "piece"}:
        inner = re.search(rf"\(\s*({_NUMBER})\s*(g|gm|grams?|kg|ml|l)\b[^)]*\)", rest)
        if inner:
            quantity *= _to_float(inner.group(1))
            unit = _UNIT_LOOKUP[inner.group(2)]

    return ParsedIngredient(raw, quantity, unit, canonical_name(rest))
