"""RasoiRAG web app.

Usage: python -m app.gradio_app
"""
import logging
import re
import sys

from config import (
    BM25_CANDIDATES, DENSE_CANDIDATES, EMBEDDING_MODEL, GRADIO_SHARE, GROQ_MODEL,
    METRIC_TARGETS, METRIC_WEIGHTS, OVERLAP_THRESHOLD, RERANKER_MODEL, RRF_K, TOP_K, USE_RERANKER,
)

import gradio as gr
from PIL import Image

from app.clip_classifier import MIN_CONFIDENCE, classify_dish
from enrichment.cost_estimator import estimate_cost, parse_budget
from enrichment.diet_rules import detect_diets, normalize_diets
from enrichment.recipe_scorer import APPLIANCE_LABELS, score_recipe, verdict
from enrichment.substitution_model import get_substitutes
from evaluation.metrics import evaluate_recipe, load_results, save_result
from generation.groq_client import LLMError
from generation.llm import generate_recipe
from generation.recipe_parser import parse_minutes, parse_recipe
from retrieval.hybrid_retriever import (
    IndexNotReadyError, SearchIndex, hybrid_retrieve, load_search_index,
)
from retrieval.query_expander import optimize_query

log = logging.getLogger(__name__)

DIETS = ["None", "Vegetarian", "Vegan", "Gluten-free", "Dairy-free", "Jain", "Halal"]
APPLIANCES = ["None", "Stovetop only", "Microwave only", "Oven", "Air fryer", "Pressure cooker"]
DEFAULT_SERVINGS = 2
METRIC_LABELS = {
    "ingredient_grounding": "Ingredient grounding",
    "query_relevance": "Query relevance",
    "retrieval_precision": "Retrieval precision",
    "pantry_usage": "Pantry usage",
}


# ── Formatting helpers ────────────────────────────────────────
def _md(text) -> str:
    """Make outside text safe to place inside Markdown."""
    text = " ".join(str(text).split()).replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"([\\`*_\[\]|~#])", r"\\\1", text)


def _split_list(text: str) -> list[str]:
    return [item.strip() for item in re.split(r"[,\n]", text or "") if item.strip()]


def _number(value) -> str:
    return "Not checked" if value is None else f"{value:.2f}"


def _diet_names(diets: list[str]) -> str:
    return ", ".join(d.replace("_", "-") for d in diets)


def format_cost(cost: dict, budget: float | None = None) -> str:
    if cost["total_cost"] is None:
        return "No prices are available for these ingredients."
    total = cost["total_cost"] + ("" if cost["is_complete"] else " or more")
    lines = [
        f"### {cost['budget_category']}",
        f"**Total:** {total}, or {cost['cost_per_serving']} per serving for {cost['servings']}",
    ]
    if budget:
        within = cost["total_cost_value"] <= budget
        if within and cost["is_complete"]:
            lines.append(f"✅ Within your budget of ₹{budget:g}")
        elif within:
            lines.append(f"⚠️ The priced items fit your budget of ₹{budget:g}, but some prices are missing")
        else:
            lines.append(f"⚠️ Over your budget of ₹{budget:g}")
    rows = ["| Ingredient | Cost | Price used |", "|---|---|---|"]
    for item in cost["breakdown"]:
        if item["cost"] is None:
            rows.append(f"| {_md(item['ingredient'])} | Unknown | No price |")
        else:
            note = " (amount assumed)" if item["assumed_amount"] else ""
            rows.append(f"| {_md(item['ingredient'])} | {item['cost']} | {item['matched_to']}, "
                        f"{item['unit_price']}{note} |")
    lines.append("\n".join(rows))
    lines.append("*Approximate 2024 prices.*")
    return "\n\n".join(lines)


def _duration(minutes: float) -> str:
    hours, rest = divmod(round(minutes), 60)
    parts = [f"{hours} h"] * bool(hours) + [f"{rest} min"] * bool(rest)
    return " ".join(parts)


def format_score(score: dict, stated_minutes: float | None = None) -> str:
    rows = [
        f"### {verdict(score['overall_score'])}: {score['overall_score']:.2f} out of 1",
        "| Part | Score |\n|---|---|\n"
        f"| Step order and flow | {_number(score['coherence_score'])} |\n"
        f"| Your constraints | {_number(score['constraint_score'])} |\n"
        f"| Fits your ingredients | {_number(score['feasibility_score'])} |",
    ]
    if score["constraint_checks"]:
        checks = ", ".join(f"{name.replace('_', '-')} {value:.2f}"
                           for name, value in score["constraint_checks"].items())
        rows.append(f"Constraints checked: {checks}")
    total = score["total_time_minutes"]
    if total and total != stated_minutes:
        waits = ", ".join(f"{_duration(m)} {kind}" for kind, m in score["waiting_minutes"].items())
        rows.append(f"⏳ **Plan for about {_duration(total)}**, including {waits}.")
    return "\n\n".join(rows)


# ── Handlers ──────────────────────────────────────────────────
def generate(index: SearchIndex, text, image, pantry_text, diet, appliance, time_limit, budget_text):
    """Return (summary, recipe text, cost, score, session)."""
    def stop(message, summary=""):
        return "\n\n".join(filter(None, [summary, f"⚠️ {message}"])), "", "", "", None

    notes = (text or "").strip()
    if image is None and not notes:
        return stop("Describe a recipe or upload a photo first.")

    summary, dish = "", ""
    if image is not None:
        name, confidence = classify_dish(Image.fromarray(image))
        if name is None or confidence < MIN_CONFIDENCE:
            guess = f" The closest match was {name} ({confidence:.0%})." if name else ""
            if not notes:
                return stop(f"I could not recognise a dish in this photo.{guess} "
                            "Type the dish name in the notes and try again.")
            summary = f"**Photo:** not recognised, using your notes.{guess}"
        else:
            dish = name
            summary = f"**Dish in the photo:** {name} ({confidence:.0%} confidence)"
    request = f"{dish}. {notes}".strip(". ") if dish else notes
    if notes:
        summary = "\n\n".join(filter(None, [summary, f"**Request:** {_md(notes)}"]))

    query = optimize_query(request)
    chosen = [] if diet in (None, "None") else [diet]
    diets = normalize_diets([*chosen, *query["diets"]])
    exclusions = query["exclusions"]
    if diets:
        summary += f"\n\n**Diet:** {_diet_names(diets)}"
    if exclusions:
        summary += f"\n\n**Leaving out:** {_md(', '.join(exclusions))}"

    references = hybrid_retrieve(query["optimized_query"], index, exclusions, diets, request)
    if not references:
        return stop("No recipes match these restrictions. Try removing one.", summary)
    summary += "\n\n**Based on these recipes:**\n\n" + "\n".join(
        f"- {_md(r['title'])}" for r in references
    )

    pantry = _split_list(pantry_text)
    appliance = None if appliance in (None, "None") else appliance
    try:
        recipe = generate_recipe(request, references, {
            "ingredients": pantry, "diets": diets, "exclusions": exclusions,
            "appliance": appliance, "time": (time_limit or "").strip(),
            "budget": (budget_text or "").strip(),
        })
    except LLMError as error:
        return stop(str(error), summary)

    if recipe.problems:
        items = "; ".join(_md(p) for p in recipe.problems)
        summary = f"🚫 **Check before cooking.** These ingredients may break your restrictions: {items}\n\n" + summary

    parsed = recipe.parsed
    servings = parsed.servings or DEFAULT_SERVINGS
    budget = parse_budget(budget_text, servings)
    cost = estimate_cost(parsed.ingredients, servings)
    score = score_recipe(
        parsed.steps, parsed.ingredients, pantry, diets,
        APPLIANCE_LABELS[appliance.lower()] if appliance else None,
        parse_minutes(time_limit), parsed.minutes, budget, cost["total_cost_value"],
    )
    session = {"query": request, "references": references}
    return summary, recipe.text, format_cost(cost, budget), format_score(score, parsed.minutes), session


_SUBSTITUTE_PATTERNS = [
    r"(?:substitutes?|alternatives?|replacements?|swap)\s+(?:for|to|of)\s+(.+)",
    r"(?:replace|instead of|(?:do not|don't) have|out of|without)\s+(?:any\s+|the\s+)?(.+)",
    r"(.+?)\s+(?:substitutes?|alternatives?|replacements?)$",
]


def find_ingredient(query: str) -> str:
    """Pick the ingredient out of a question like "vegan alternative to butter?"."""
    text = re.sub(r"[?!.]+$", "", query.lower().replace("’", "'").strip())
    for pattern in _SUBSTITUTE_PATTERNS:
        match = re.search(pattern, text)
        if match:
            text = match.group(1)
            break
    text = re.split(r"\s+(?:in|for|with|because|so)\s+", text)[0]
    diet_words = r"\b(?:vegan|vegetarian|jain|halal|diabetic|(?:gluten|dairy)[-\s]?free|plant[-\s]?based)\b"
    return " ".join(re.sub(diet_words, " ", text).split())


def substitute(query, limit):
    query = (query or "").strip()
    ingredient = find_ingredient(query)
    if not ingredient:
        return "Enter an ingredient, for example: vegan alternative to butter"
    diets = detect_diets(query)
    results = get_substitutes(ingredient, int(limit), diets)
    suffix = f" ({_diet_names(diets)})" if diets else ""
    if not results:
        return f"No good substitutes found for **{_md(ingredient)}**{suffix}."
    rows = [f"### Substitutes for {_md(ingredient)}{suffix}",
            "| | Substitute | Source | Shared flavour | Text similarity |\n|---|---|---|---|---|"]
    for number, item in enumerate(results, 1):
        source = "Curated list" if item["source"] == "curated_kb" else "Similarity match"
        rows[-1] += (f"\n| {number} | **{item['ingredient'].capitalize()}** | {source} | "
                     f"{item['flavor_similarity']:.2f} | {item['embedding_similarity']:.2f} |")
    rows.append("*Curated picks are listed best first. Similarity matches are suggestions to try.*")
    return "\n\n".join(rows)


def cost_only(ingredients_text, servings):
    ingredients = [line.strip() for line in (ingredients_text or "").splitlines() if line.strip()]
    if not ingredients:
        return "Enter at least one ingredient."
    return format_cost(estimate_cost(ingredients, int(servings)))


def evaluate(index: SearchIndex, recipe_text, pantry_text, session):
    if not (recipe_text or "").strip():
        return "Generate a recipe in the Kitchen or Image tab first. It will appear here."
    if not session:
        return "Generate a recipe first, so there are references to compare with."
    parsed = parse_recipe(recipe_text)
    if not parsed.ingredients or not parsed.steps:
        return "I could not find an ingredients list and steps in this text."
    scores = evaluate_recipe(
        session["query"], recipe_text, parsed.ingredients, session["references"],
        _split_list(pantry_text), index.embedder,
    )
    note = ""
    try:
        save_result(session["query"], recipe_text, scores)
    except OSError as error:
        log.warning("Could not save the evaluation: %s", error)
        note = "\n\n⚠️ The result could not be saved to the Metrics tab."
    return (f"### Overall: {scores['overall_score']:.2f} out of 1\n\n{_metric_table(scores)}\n\n"
            f"Compared with the recipes found for: {_md(session['query'])}{note}")


def _metric_table(scores) -> str:
    rows = ["| Metric | Score | Target | Met |", "|---|---|---|---|"]
    for name, label in METRIC_LABELS.items():
        value = scores[name]
        if value is None or value != value:  # None or NaN
            rows.append(f"| {label} | Not checked | {METRIC_TARGETS[name]:.2f} | |")
        else:
            met = "✅" if value >= METRIC_TARGETS[name] else "❌"
            rows.append(f"| {label} | {value:.2f} | {METRIC_TARGETS[name]:.2f} | {met} |")
    return "\n".join(rows)


def show_metrics():
    results = load_results()
    if results.empty:
        return "No evaluations yet. Generate a recipe, then run it through the Evaluator tab."
    latest = results.tail(10)
    rows = ["| Request | " + " | ".join(METRIC_LABELS.values()) + " | Overall |",
            "|---" * (len(METRIC_LABELS) + 2) + "|"]
    for _, row in latest.iloc[::-1].iterrows():
        cells = ["–" if row[m] != row[m] else f"{row[m]:.2f}" for m in METRIC_LABELS]
        rows.append(f"| {_md(row['query'])[:60]} | " + " | ".join(cells) + f" | {row['overall_score']:.2f} |")
    averages = latest[list(METRIC_LABELS)].mean()
    return (f"### Average of the last {len(latest)}: {latest['overall_score'].mean():.2f}\n\n"
            f"{_metric_table(averages)}\n\n### Recent evaluations\n\n" + "\n".join(rows))


def _statistics(index: SearchIndex) -> str:
    weights = ", ".join(f"{METRIC_LABELS[m].lower()} {w:.0%}" for m, w in METRIC_WEIGHTS.items())
    return f"""
### Data
- **Recipes:** {len(index.df):,}, from the [6000+ Indian Food Recipes Dataset](https://data.mendeley.com/datasets/xsphgmmh7b/1) (CC BY 4.0)

### Models
- **Recipe writing:** {GROQ_MODEL} on Groq
- **Search embeddings:** {EMBEDDING_MODEL}
- **Reranking:** {RERANKER_MODEL if USE_RERANKER else "off"}
- **Photo recognition:** CLIP, 30 dishes

### Search settings
- {BM25_CANDIDATES} keyword and {DENSE_CANDIDATES} semantic candidates, merged with Reciprocal Rank Fusion (k = {RRF_K}), top {TOP_K} kept

### Evaluation
- Overall score weights: {weights}
- A reference counts as relevant when it shares {OVERLAP_THRESHOLD} or more ingredients with the recipe
- The targets were chosen for this project and are not an outside benchmark
"""


# ── Layout ────────────────────────────────────────────────────
THEME = gr.themes.Soft(primary_hue="orange", secondary_hue="amber", neutral_hue="stone")


def _recipe_tab(index: SearchIndex, with_image: bool):
    """Inputs and results shared by the Kitchen and Image tabs."""
    with gr.Row():
        with gr.Column():
            image = gr.Image(label="Dish photo", type="numpy") if with_image else gr.State(None)
            text = gr.Textbox(
                label="Notes (optional)" if with_image else "What would you like to cook?",
                placeholder="make it vegan" if with_image else "quick dal with spinach, no garlic",
                lines=2,
            )
            pantry = gr.Textbox(label="Ingredients you have (optional)",
                                placeholder="paneer, spinach, onion, tomato")
            with gr.Row():
                diet = gr.Dropdown(DIETS, value="None", label="Diet")
                appliance = gr.Dropdown(APPLIANCES, value="None", label="Appliance")
            with gr.Row():
                time_limit = gr.Textbox(label="Time limit", placeholder="30 minutes")
                budget = gr.Textbox(label="Budget", placeholder="₹200")
            button = gr.Button("Generate recipe", variant="primary")
            summary = gr.Markdown()
        with gr.Column():
            recipe = gr.Textbox(label="Recipe", lines=22, interactive=False)
    with gr.Row():
        with gr.Column():
            gr.Markdown("## Cost")
            cost = gr.Markdown()
        with gr.Column():
            gr.Markdown("## Recipe score")
            score = gr.Markdown()

    def run(*values):
        return generate(index, *values)

    inputs = [text, image, pantry, diet, appliance, time_limit, budget]
    return button, run, inputs, [summary, recipe, cost, score], pantry


def build_app(index: SearchIndex) -> gr.Blocks:
    with gr.Blocks(title="RasoiRAG") as demo:
        session = gr.State(None)  # the last request and its references, per visitor
        gr.Markdown("# RasoiRAG\nIndian recipes written for your ingredients, diet, time and budget.")

        with gr.Tab("Kitchen"):
            kitchen = _recipe_tab(index, with_image=False)
        with gr.Tab("Image"):
            photo = _recipe_tab(index, with_image=True)

        with gr.Tab("Substitution"):
            with gr.Row():
                with gr.Column():
                    sub_query = gr.Textbox(label="Which ingredient do you need to replace?",
                                           placeholder="vegan alternative to butter")
                    sub_limit = gr.Slider(1, 5, value=4, step=1, label="Maximum suggestions")
                    sub_button = gr.Button("Find substitutes", variant="primary")
                with gr.Column():
                    sub_output = gr.Markdown()
            gr.on([sub_button.click, sub_query.submit], substitute, [sub_query, sub_limit],
                  sub_output, api_name="substitute")

        with gr.Tab("Cost Estimator"):
            with gr.Row():
                with gr.Column():
                    cost_input = gr.Textbox(label="Ingredients, one per line", lines=10,
                                            placeholder="200 g paneer\n2 onions\n1 tbsp ghee")
                    cost_servings = gr.Slider(1, 10, value=2, step=1, label="Servings")
                    cost_button = gr.Button("Estimate cost", variant="primary")
                with gr.Column():
                    cost_output = gr.Markdown()
            cost_button.click(cost_only, [cost_input, cost_servings], cost_output, api_name="cost")

        with gr.Tab("Evaluator"):
            gr.Markdown("Checks your last generated recipe against the recipes it was based on.")
            with gr.Row():
                with gr.Column():
                    eval_recipe = gr.Textbox(label="Recipe", lines=14)
                    eval_pantry = gr.Textbox(label="Ingredients you had (optional)")
                    eval_button = gr.Button("Evaluate", variant="primary")
                with gr.Column():
                    eval_output = gr.Markdown()

            def run_evaluation(*values):
                return evaluate(index, *values)

            eval_button.click(run_evaluation, [eval_recipe, eval_pantry, session], eval_output,
                              api_name="evaluate")

        with gr.Tab("Metrics") as metrics_tab:
            metrics_output = gr.Markdown()
            refresh = gr.Button("Refresh")
            gr.on([metrics_tab.select, refresh.click], show_metrics, None, metrics_output,
                  api_name="metrics")

        with gr.Tab("Statistics"):
            gr.Markdown(_statistics(index))

        # Wired last because generating a recipe also fills in the Evaluator tab.
        for name, (button, run, inputs, outputs, pantry) in (("generate", kitchen), ("from_photo", photo)):
            button.click(run, inputs, [*outputs, session], api_name=name).then(
                lambda recipe, items: (recipe, items, ""), [outputs[1], pantry],
                [eval_recipe, eval_pantry, eval_output], api_visibility="private",
            )
    return demo


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    print("Loading recipes and models...")
    try:
        index = load_search_index()
    except IndexNotReadyError as error:
        sys.exit(str(error))
    build_app(index).launch(share=GRADIO_SHARE, theme=THEME, inbrowser=False)


if __name__ == "__main__":
    main()
