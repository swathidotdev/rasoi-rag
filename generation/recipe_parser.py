"""Read ingredients, steps, time and servings out of generated recipe text."""
import re
from dataclasses import dataclass, field

_HEADINGS = [
    ("time", r"(?:estimated|total|cooking|cook|prep|preparation)[\w\s+&]*\btime\b"),
    ("serves", r"(?:serves|servings?|yields?)\b"),
    ("ingredients", r"ingredients?\b"),
    ("steps", r"(?:instructions?|directions?|method|steps|preparation|procedure)\b"),
    ("other", r"(?:recipe name|title|notes?|tips?|nutrition\w*|variations?|storage)\b"),
]


@dataclass
class ParsedRecipe:
    ingredients: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    time_text: str = ""
    minutes: int | None = None
    servings: int | None = None


def _plain(line: str) -> str:
    """Remove Markdown emphasis and heading marks."""
    line = re.sub(r"\*\*|__|`", "", line)
    return re.sub(r"^\s*#+\s*", "", line).strip()


def _heading(line: str) -> tuple[str, str] | None:
    """Return (section, text after the heading) if the line is a heading."""
    for name, pattern in _HEADINGS:
        match = re.match(rf"^{pattern}\s*(?:\([^)]*\))?\s*(:|$)\s*(.*)$", line, re.IGNORECASE)
        if match:
            return name, match.group(2).strip()
    return None


def parse_minutes(text: str) -> int | None:
    """Read a duration. "10 min prep + 1 hour" is 70; "30-40 minutes" is 40."""
    text = str(text or "").lower()
    text = re.sub(r"(\d+)\s+1/2|(\d+)\s*½", lambda m: f"{m.group(1) or m.group(2)}.5", text)
    text = re.sub(r"\bhalf an hour\b", "30 min", text)
    text = re.sub(r"\ban hour\b", "1 hour", text)
    text = re.sub(r"\d+(?:\.\d+)?\s*(?:-|–|to)\s*(?=\d)", "", text)  # keep the upper end
    total = re.search(r"total[^\d]*(.*)", text)
    if total and re.search(r"\d", total.group(1)):
        text = total.group(1)
    hours = sum(float(n) for n in re.findall(r"(\d+(?:\.\d+)?)\s*h(?:ours?|rs?)?\b", text))
    minutes = sum(float(n) for n in re.findall(r"(\d+(?:\.\d+)?)\s*m(?:in(?:ute)?s?)?\b", text))
    if hours or minutes:
        return round(hours * 60 + minutes)
    number = re.search(r"\d+", text)
    return int(number.group()) or None if number else None


def parse_recipe(text: str) -> ParsedRecipe:
    recipe = ParsedRecipe()
    section = None
    for raw in str(text or "").splitlines():
        line = _plain(raw)
        if not line or re.fullmatch(r"[-=_*\s]+", line):
            continue
        heading = _heading(line)
        if heading:
            section, line = heading
            if not line:
                continue
            if section == "time":
                recipe.time_text = recipe.time_text or line
                section = None
                continue
            if section == "serves":
                number = re.search(r"\d+", line)
                recipe.servings = int(number.group()) if number else None
                section = None
                continue
        item = re.sub(r"^(?:[-•*+]|\d+[.)]|step\s+\d+\s*[:.)-])\s*", "", line, flags=re.IGNORECASE)
        item = item.strip()
        # "For the gravy:" is a sub-heading, not an ingredient or step.
        if not item or item.endswith(":"):
            continue
        if section == "ingredients":
            recipe.ingredients.append(item)
        elif section == "steps":
            recipe.steps.append(item)
    recipe.minutes = parse_minutes(recipe.time_text)
    return recipe
