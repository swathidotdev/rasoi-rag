"""Estimate recipe cost in rupees.

Prices are rough 2024 retail figures typed in by hand. They are good enough to
compare recipes, not to plan a budget to the rupee.

Every amount is converted to grams, then priced from the item's own unit, so
"200 g paneer" and "1 cup paneer" are comparable.
"""
import re

from enrichment.ingredient_parser import (
    canonical_name, contains_name, parse_ingredient,
)

# Price per unit, in rupees.
PRICE_DB = {
    # Lentils and Legumes (per 100g)
    "toor dal":         {"price": 14, "unit": "100g"},
    "moong dal":        {"price": 12, "unit": "100g"},
    "chana dal":        {"price": 10, "unit": "100g"},
    "urad dal":         {"price": 13, "unit": "100g"},
    "masoor dal":       {"price": 10, "unit": "100g"},
    "rajma":            {"price": 14, "unit": "100g"},
    "chickpea":         {"price": 10, "unit": "100g"},
    "green moong":      {"price": 12, "unit": "100g"},
    "black eyed peas":  {"price": 10, "unit": "100g"},
    "horse gram":       {"price": 8,  "unit": "100g"},
    "lobia":            {"price": 10, "unit": "100g"},
    "soybean":          {"price": 8,  "unit": "100g"},

    # Grains and Flours (per 100g)
    "rice":             {"price": 6,  "unit": "100g"},
    "wheat":            {"price": 4,  "unit": "100g"},
    "atta":             {"price": 5,  "unit": "100g"},
    "maida":            {"price": 4,  "unit": "100g"},
    "besan":            {"price": 8,  "unit": "100g"},
    "sooji":            {"price": 5,  "unit": "100g"},
    "poha":             {"price": 6,  "unit": "100g"},
    "ragi":             {"price": 7,  "unit": "100g"},
    "bajra":            {"price": 5,  "unit": "100g"},
    "jowar":            {"price": 5,  "unit": "100g"},
    "barley":           {"price": 6,  "unit": "100g"},
    "sabudana":         {"price": 10, "unit": "100g"},
    "corn flour":       {"price": 6,  "unit": "100g"},

    # Dairy (per standard unit)
    "milk":             {"price": 28, "unit": "500ml"},
    "curd":             {"price": 30, "unit": "500g"},
    "yogurt":           {"price": 30, "unit": "500g"},
    "paneer":           {"price": 80, "unit": "200g"},
    "ghee":             {"price": 55, "unit": "100g"},
    "butter":           {"price": 55, "unit": "100g"},
    "cream":            {"price": 35, "unit": "200ml"},
    "khoya":            {"price": 50, "unit": "100g"},
    "condensed milk":   {"price": 60, "unit": "400g"},
    "buttermilk":       {"price": 20, "unit": "500ml"},

    # Vegetables (per piece or 100g)
    "onion":            {"price": 3,  "unit": "piece"},
    "tomato":           {"price": 4,  "unit": "piece"},
    "potato":           {"price": 3,  "unit": "piece"},
    "spinach":          {"price": 20, "unit": "bunch"},
    "okra":             {"price": 8,  "unit": "100g"},
    "eggplant":         {"price": 15, "unit": "piece"},
    "bitter gourd":     {"price": 10, "unit": "piece"},
    "bottle gourd":     {"price": 20, "unit": "piece"},
    "cauliflower":      {"price": 30, "unit": "piece"},
    "cabbage":          {"price": 25, "unit": "piece"},
    "peas":             {"price": 15, "unit": "100g"},
    "carrot":           {"price": 5,  "unit": "piece"},
    "radish":           {"price": 5,  "unit": "piece"},
    "beetroot":         {"price": 8,  "unit": "piece"},
    "french beans":     {"price": 12, "unit": "100g"},
    "raw banana":       {"price": 8,  "unit": "piece"},
    "yam":              {"price": 10, "unit": "100g"},
    "taro root":        {"price": 10, "unit": "100g"},
    "raw jackfruit":    {"price": 30, "unit": "piece"},
    "drumstick":        {"price": 5,  "unit": "piece"},

    # Spices (per small quantity used in cooking)
    "cumin":            {"price": 2,  "unit": "tsp"},
    "coriander":        {"price": 1,  "unit": "tsp"},
    "turmeric":         {"price": 1,  "unit": "tsp"},
    "ginger":           {"price": 3,  "unit": "piece"},
    "garlic":           {"price": 2,  "unit": "piece"},
    "mustard seeds":    {"price": 1,  "unit": "tsp"},
    "fenugreek":        {"price": 1,  "unit": "tsp"},
    "cardamom":         {"price": 1,  "unit": "piece"},
    "clove":            {"price": 0.5,  "unit": "piece"},
    "cinnamon":         {"price": 2,  "unit": "piece"},
    "black pepper":     {"price": 1,  "unit": "tsp"},
    "red chili":        {"price": 1,  "unit": "tsp"},
    "green chili":      {"price": 1,  "unit": "piece"},
    "asafoetida":       {"price": 1,  "unit": "pinch"},
    "saffron":          {"price": 10, "unit": "pinch"},
    "fennel seeds":     {"price": 1,  "unit": "tsp"},
    "star anise":       {"price": 2,  "unit": "piece"},
    "nutmeg":           {"price": 2,  "unit": "piece"},
    "bay leaf":         {"price": 1,  "unit": "piece"},
    "curry leaves":     {"price": 2,  "unit": "sprig"},
    "carom seeds":      {"price": 1,  "unit": "tsp"},
    "dry mango powder": {"price": 1,  "unit": "tsp"},
    "garam masala":     {"price": 2,  "unit": "tsp"},
    "kasuri methi":     {"price": 1,  "unit": "tsp"},
    "chaat masala":     {"price": 2,  "unit": "tsp"},
    "tamarind":         {"price": 5,  "unit": "small ball"},

    # Oils (per tbsp)
    "coconut oil":      {"price": 5,  "unit": "tbsp"},
    "mustard oil":      {"price": 4,  "unit": "tbsp"},
    "groundnut oil":    {"price": 4,  "unit": "tbsp"},
    "sesame oil":       {"price": 5,  "unit": "tbsp"},
    "sunflower oil":    {"price": 3,  "unit": "tbsp"},
    "refined oil":      {"price": 3,  "unit": "tbsp"},
    "oil":              {"price": 3,  "unit": "tbsp"},

    # Nuts and Seeds (per 10g)
    "cashew":           {"price": 15, "unit": "10g"},
    "almond":           {"price": 12, "unit": "10g"},
    "peanut":           {"price": 4,  "unit": "10g"},
    "sesame seeds":     {"price": 3,  "unit": "tsp"},
    "coconut":          {"price": 20, "unit": "piece"},
    "poppy seeds":      {"price": 3,  "unit": "tsp"},
    "walnut":           {"price": 15, "unit": "10g"},
    "pistachio":        {"price": 20, "unit": "10g"},

    # Fruits
    "mango":            {"price": 30, "unit": "piece"},
    "banana":           {"price": 5,  "unit": "piece"},
    "lemon":            {"price": 5,  "unit": "piece"},
    "lime":             {"price": 5,  "unit": "piece"},
    "pomegranate":      {"price": 40, "unit": "piece"},
    "dates":            {"price": 5,  "unit": "piece"},

    # Sweeteners
    "sugar":            {"price": 5,  "unit": "100g"},
    "jaggery":          {"price": 6,  "unit": "100g"},
    "honey":            {"price": 15, "unit": "tbsp"},

    # Others
    "salt":             {"price": 1,  "unit": "tsp"},
    "baking soda":      {"price": 1,  "unit": "tsp"},
    "baking powder":    {"price": 1,  "unit": "tsp"},
    "vinegar":          {"price": 2,  "unit": "tbsp"},
    "rose water":       {"price": 3,  "unit": "tbsp"},
    "bread":            {"price": 5,  "unit": "slice"},
    "water":            {"price": 0,  "unit": "cup"},
    "ice":              {"price": 0,  "unit": "cup"},

    # Meat, fish and eggs
    "chicken":          {"price": 28, "unit": "100g"},
    "mutton":           {"price": 80, "unit": "100g"},
    "pork":             {"price": 40, "unit": "100g"},
    "fish":             {"price": 45, "unit": "100g"},
    "prawn":            {"price": 65, "unit": "100g"},
    "egg":              {"price": 7,  "unit": "piece"},

    # More dairy and alternatives
    "cheese":           {"price": 60, "unit": "100g"},
    "tofu":             {"price": 40, "unit": "200g"},
    "coconut milk":     {"price": 50, "unit": "200ml"},
    "coconut cream":    {"price": 60, "unit": "200ml"},
    "almond milk":      {"price": 60, "unit": "200ml"},
    "peanut butter":    {"price": 6,  "unit": "tbsp"},
    "milk powder":      {"price": 45, "unit": "100g"},

    # More vegetables and herbs
    "capsicum":         {"price": 12, "unit": "piece"},
    "mushroom":         {"price": 25, "unit": "100g"},
    "cucumber":         {"price": 10, "unit": "piece"},
    "corn":             {"price": 12, "unit": "100g"},
    "broccoli":         {"price": 25, "unit": "100g"},
    "pumpkin":          {"price": 5,  "unit": "100g"},
    "sweet potato":     {"price": 8,  "unit": "piece"},
    "zucchini":         {"price": 20, "unit": "piece"},
    "spring onion":     {"price": 15, "unit": "bunch"},
    "shallot":          {"price": 2,  "unit": "piece"},
    "coriander leaves": {"price": 10, "unit": "bunch"},
    "mint":             {"price": 10, "unit": "bunch"},
    "fenugreek leaves": {"price": 15, "unit": "bunch"},
    "basil":            {"price": 20, "unit": "bunch"},
    "parsley":          {"price": 20, "unit": "bunch"},

    # More grains, sauces and pantry items
    "rice flour":       {"price": 7,  "unit": "100g"},
    "oats":             {"price": 18, "unit": "100g"},
    "pasta":            {"price": 18, "unit": "100g"},
    "noodles":          {"price": 18, "unit": "100g"},
    "vermicelli":       {"price": 10, "unit": "100g"},
    "quinoa":           {"price": 40, "unit": "100g"},
    "tomato puree":     {"price": 12, "unit": "100g"},
    "tomato ketchup":   {"price": 2,  "unit": "tbsp"},
    "soy sauce":        {"price": 3,  "unit": "tbsp"},
    "ginger garlic paste": {"price": 3, "unit": "tbsp"},
    "vegetable stock":  {"price": 5,  "unit": "cup"},
    "chicken stock":    {"price": 10, "unit": "cup"},
    "olive oil":        {"price": 12, "unit": "tbsp"},
    "brown sugar":      {"price": 12, "unit": "100g"},
    "raisins":          {"price": 5,  "unit": "10g"},
    "onion powder":     {"price": 3,  "unit": "tsp"},
    "garlic powder":    {"price": 3,  "unit": "tsp"},
    "paprika":          {"price": 3,  "unit": "tsp"},
    "oregano":          {"price": 3,  "unit": "tsp"},
    "nigella seeds":    {"price": 1,  "unit": "tsp"},
    "sambar powder":    {"price": 2,  "unit": "tsp"},
    "yeast":            {"price": 3,  "unit": "tsp"},
    "vanilla":          {"price": 8,  "unit": "tsp"},
    "cocoa powder":     {"price": 5,  "unit": "tbsp"},
    "chocolate":        {"price": 60, "unit": "100g"},
    "apple":            {"price": 25, "unit": "piece"},
    "orange":           {"price": 12, "unit": "piece"},
    "pineapple":        {"price": 10, "unit": "100g"},
    "strawberry":       {"price": 40, "unit": "100g"},
    "celery":           {"price": 15, "unit": "100g"},
    "thyme":            {"price": 3,  "unit": "tsp"},
    "rosemary":         {"price": 3,  "unit": "tsp"},
    "mixed herbs":      {"price": 3,  "unit": "tsp"},
    "mace":             {"price": 8,  "unit": "tsp"},
    "soya chunks":      {"price": 15, "unit": "100g"},
}

# ── Unit conversion ───────────────────────────────────────────
_ML_PER_UNIT = {"ml": 1, "l": 1000, "tsp": 5, "tbsp": 15, "cup": 240, "glass": 240}
_G_PER_UNIT = {
    "g": 1, "kg": 1000, "oz": 28.35, "lb": 454, "strand": 0.01, "pinch": 0.3, "inch": 10, "slice": 25, "bunch": 100,
    "sprig": 2, "handful": 25, "can": 400, "stick": 3, "small ball": 15,
}

# Approximate weight of one piece, in grams.
_PIECE_G = {
    "onion": 110, "tomato": 100, "potato": 120, "sweet potato": 150, "eggplant": 250,
    "bitter gourd": 120, "bottle gourd": 600, "cauliflower": 600,
    "cabbage": 700, "carrot": 70, "radish": 120, "beetroot": 120, "raw banana": 130,
    "raw jackfruit": 500, "drumstick": 60, "ginger": 10, "garlic": 4, "cardamom": 0.2,
    "clove": 0.1, "cinnamon": 3, "green chili": 5, "red chili": 1, "star anise": 1,
    "nutmeg": 5, "bay leaf": 0.3, "curry leaves": 0.1, "coconut": 400, "mango": 250,
    "banana": 110, "lemon": 60, "lime": 50, "pomegranate": 250, "dates": 8, "egg": 50,
    "capsicum": 130, "cucumber": 200, "zucchini": 200, "shallot": 20, "okra": 12,
    "french beans": 6, "mushroom": 15, "cashew": 1.5, "almond": 1.2, "walnut": 4,
    "pistachio": 0.7, "peanut": 0.7, "raisins": 0.5, "black pepper": 0.05, "prawn": 15,
    "bread": 25, "taro root": 60, "corn": 200, "spinach": 5, "mint": 0.1, "apple": 180, "orange": 150,
}

# Grams per millilitre, for measuring spoons and cups. Default 0.8.
_DENSITY = {
    **dict.fromkeys(["atta", "maida", "besan", "rice flour", "corn flour", "ragi",
                     "bajra", "jowar", "cocoa powder", "milk powder"], 0.5),
    **dict.fromkeys(["poha", "oats", "vermicelli", "pasta", "mushroom", "cabbage",
                     "cauliflower", "broccoli", "raisins", "coconut"], 0.4),
    **dict.fromkeys(["spinach", "mint", "coriander leaves", "fenugreek leaves", "basil",
                     "parsley", "spring onion", "kasuri methi", "curry leaves"], 0.12),
    **dict.fromkeys(["cumin", "coriander", "turmeric", "red chili", "garam masala",
                     "fennel seeds", "cardamom", "clove", "cinnamon", "black pepper",
                     "oregano", "paprika", "chaat masala", "dry mango powder",
                     "sambar powder", "carom seeds"], 0.45),
    **dict.fromkeys(["milk", "buttermilk", "curd", "yogurt", "cream", "coconut milk",
                     "coconut cream", "water", "vinegar", "soy sauce", "almond milk",
                     "vegetable stock", "chicken stock"], 1.0),
    **dict.fromkeys(["onion", "tomato", "potato", "carrot", "capsicum", "cheese",
                     "paneer", "cashew", "almond", "peanut", "walnut", "pistachio"], 0.55),
    "honey": 1.4, "salt": 1.2, "saffron": 0.1,
}

_CANONICAL_KEYS = {canonical_name(key): key for key in PRICE_DB}


def find_price_key(name: str) -> str | None:
    """Match a canonical ingredient name to a price list entry, on whole words.

    The longest match wins, then the one nearest the end of the name, because
    the last word is usually the food itself ("cream cheese" is a cheese).
    """
    if not name:
        return None
    if name in _CANONICAL_KEYS:
        return _CANONICAL_KEYS[name]
    inside = [k for k in _CANONICAL_KEYS if contains_name(name, k)]
    if inside:
        best = max(inside, key=lambda k: (len(k.split()), f" {name} ".rfind(f" {k} ")))
        return _CANONICAL_KEYS[best]
    # "curry leaf" may be written "curry"; allow a name that starts an entry.
    starts = [k for k in _CANONICAL_KEYS if k.startswith(f"{name} ")]
    return _CANONICAL_KEYS[min(starts, key=len)] if starts else None


def _split_unit(unit: str) -> tuple[float, str]:
    match = re.match(r"^(\d+)(g|ml)$", unit)
    return (float(match.group(1)), match.group(2)) if match else (1.0, unit)


def _to_grams(amount: float, unit: str, key: str) -> float | None:
    if unit in _ML_PER_UNIT:
        return amount * _ML_PER_UNIT[unit] * _DENSITY.get(key, 0.8)
    if unit == "piece":
        return amount * _PIECE_G[key] if key in _PIECE_G else None
    if unit in _G_PER_UNIT:
        return amount * _G_PER_UNIT[unit]
    return None


def _item_cost(quantity: float | None, unit: str | None, key: str) -> tuple[float, bool]:
    """Return (cost, assumed). `assumed` means the amount had to be guessed."""
    price = PRICE_DB[key]["price"]
    price_amount, price_unit = _split_unit(PRICE_DB[key]["unit"])
    if quantity is None:
        return price, True                      # "ghee" -> one standard unit
    assumed = False
    if unit is None:
        # "500 chicken" almost certainly means grams, not 500 chickens.
        assumed = quantity >= 50 and price_unit in {"g", "ml"}
        unit = price_unit if assumed else "piece"
    if unit == price_unit:
        return price * quantity / price_amount, assumed
    grams = _to_grams(quantity, unit, key)
    price_grams = _to_grams(price_amount, price_unit, key)
    if grams is None or not price_grams:
        # No way to convert: "2 ghee" is two standard units, "60 ml" of a piece is one.
        return price * (quantity if unit == "piece" else 1), True
    return price * grams / price_grams, False


def _rupees(value: float) -> str:
    return f"₹{value:.2f}".removesuffix(".00")


def estimate_cost(recipe_ingredients: list[str], servings: int = 2) -> dict:
    """Estimate total and per-serving cost with a per-ingredient breakdown.

    `is_complete` is False when some prices are missing; the total then covers
    only the priced items. Raises ValueError for invalid input.
    """
    if not isinstance(recipe_ingredients, (list, tuple)) or not all(
        isinstance(item, str) for item in recipe_ingredients
    ):
        raise ValueError("ingredients must be a list of strings")
    if isinstance(servings, bool) or not isinstance(servings, int) or servings < 1:
        raise ValueError("servings must be a whole number of 1 or more")
    items = [item.strip() for item in recipe_ingredients if item.strip()]
    if not items:
        raise ValueError("no ingredients to price")

    total, breakdown, not_found = 0.0, [], []
    for item in items:
        parsed = parse_ingredient(item)
        key = find_price_key(parsed.name)
        if key is None:
            not_found.append(item)
            breakdown.append({"ingredient": item, "matched_to": None, "unit_price": None,
                              "cost": None, "assumed_amount": False})
            continue
        cost, assumed = _item_cost(parsed.quantity, parsed.unit, key)
        total += cost
        breakdown.append({
            "ingredient": item,
            "matched_to": key,
            "unit_price": f"₹{PRICE_DB[key]['price']}/{PRICE_DB[key]['unit']}",
            "cost": _rupees(cost),
            "assumed_amount": assumed,
        })

    priced_any = len(not_found) < len(items)
    return {
        "total_cost": _rupees(total) if priced_any else None,
        "total_cost_value": round(total, 2) if priced_any else None,
        "cost_per_serving": _rupees(total / servings) if priced_any else None,
        "servings": servings,
        "breakdown": breakdown,
        "ingredients_not_found": not_found,
        "is_complete": not not_found,
        "budget_category": classify_budget(total) if priced_any else "Price unavailable",
    }


def classify_budget(total_cost: float) -> str:
    if total_cost <= 50:
        return "💚 Budget friendly (under ₹50)"
    if total_cost <= 150:
        return "💛 Moderate (₹50–₹150)"
    if total_cost <= 300:
        return "🟠 Slightly expensive (₹150–₹300)"
    return "🔴 Premium (above ₹300)"


def parse_budget(text: str, servings: int = 1) -> float | None:
    """Read "under ₹200" or "50 per person" as a total in rupees."""
    match = re.search(r"\d+(?:,\d{3})*(?:\.\d+)?", str(text or ""))
    if not match:
        return None
    amount = float(match.group().replace(",", ""))
    if re.search(r"(?:per|/|each)\s*(?:person|serving|head|plate)?", str(text).lower()):
        amount *= max(servings, 1)
    return amount or None
