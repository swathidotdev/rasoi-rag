# RasoiRAG

RasoiRAG writes Indian recipes that fit what you have at home, what you can eat, how much time you have and what you want to spend.

It searches about 6,000 real recipes, passes the best matches to a language model, and checks the result. You also get an estimated cost in rupees, a recipe score and ingredient substitutes.

## Screenshots

<!-- Save each image in docs/screenshots/, then replace its placeholder row with:
     ![Kitchen tab](docs/screenshots/kitchen.png) -->

| Screen | Image |
|---|---|
| Kitchen: a generated recipe with its cost and score | *Placeholder: `docs/screenshots/kitchen.png`* |
| Image: a recipe from a dish photo | *Placeholder: `docs/screenshots/image.png`* |
| Substitution: vegan alternatives | *Placeholder: `docs/screenshots/substitution.png`* |
| Evaluator: quality metrics | *Placeholder: `docs/screenshots/evaluator.png`* |

## Features

- **Recipes from a request.** Type something like "quick dal with spinach, no garlic". Diets and unwanted ingredients are picked up from the text.
- **Recipes from a photo.** CLIP recognises 30 common dishes and shows how confident it is. If it is unsure, it asks you for the dish name.
- **Diet checks.** Vegetarian, vegan, Jain, halal, gluten-free and dairy-free rules apply to the search and to the generated recipe. If a recipe breaks a rule, the model must fix it, and you see a warning if it still fails.
- **Ingredient substitutes.** Suggestions come from a curated Indian list first, then from FlavorDB flavour data and text similarity.
- **Cost estimates.** Amounts such as "200 g" or "2 tbsp" are converted and priced, then compared with your budget.
- **Recipe score.** Combines step order, your constraints, and how well the recipe fits your ingredients.
- **Evaluation.** Measures how closely a recipe follows its sources and your request.
- **REST API.** Substitution, cost and scoring are also available over HTTP.

## How it works

```mermaid
flowchart TD
    A[Request or dish photo] --> B[Find keywords, exclusions and diets]
    B --> C[BM25 keyword search]
    B --> D[MiniLM semantic search]
    C --> E[Merge with Reciprocal Rank Fusion]
    D --> E
    E --> F[Remove recipes that break a diet or exclusion]
    F --> G[Rerank with a cross-encoder]
    G --> H[Write the recipe with an LLM on Groq]
    H --> I{Breaks a rule?}
    I -- Yes, retry once --> H
    I -- No --> J[Cost, score and evaluation]
```

## Tech stack

| Part | Tools |
|---|---|
| Web app and API | Gradio 6, Flask |
| Language model | `openai/gpt-oss-20b` on Groq |
| Search | ChromaDB, rank-bm25, MiniLM embeddings, MS MARCO cross-encoder |
| Photo recognition | CLIP ViT-B/32 |
| Data | pandas, FlavorDB |
| Tests | pytest |

## Setup

You need Python 3.13, about 3 GB of free disk space and a free [Groq API key](https://console.groq.com/keys). A GPU is not needed.

**1. Get the code and install it**

```bash
git clone https://github.com/swathidotdev/rasoi-rag.git
cd rasoi-rag
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux, then run:

```bash
pip install -r requirements.txt
```

**2. Add your API key**

Copy `.env.example` to `.env` and set `GROQ_API_KEY`.

**3. Build the recipe index (once)**

```bash
python -m scripts.build_index
```

This downloads the dataset (24 MB), checks it, and builds the search index. It takes about 4 minutes on a laptop CPU.

**4. Start the app**

```bash
python -m app.gradio_app
```

Open http://127.0.0.1:7860. Groq's free plan has a per-minute limit, so if you generate several recipes in a row, the app may pause for up to a minute.

The first photo you upload downloads the CLIP model (about 600 MB).

## Settings

Set these in `.env`. Only the first is required.

| Name | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | Generates recipes | none |
| `GROQ_MODEL` | Groq model to use | `openai/gpt-oss-20b` |
| `RECIPE_BASE_DIR` | Folder for the dataset and index | `./data` |
| `GRADIO_SHARE` | `true` creates a temporary public link. Visitors use your Groq quota. | `false` |

Search and scoring settings are in `config.py`.

## REST API

The API needs no key and no index. Start it with `python -m app.api`. It runs on port 5001.

| Route | Purpose | Required fields |
|---|---|---|
| `POST /substitute` | Find substitutes | `ingredient` |
| `POST /cost` | Estimate cost | `ingredients` |
| `POST /score` | Score a recipe | `recipe_steps`, `recipe_ingredients` |
| `POST /pipeline` | Cost, score and substitutes together | `recipe_steps`, `recipe_ingredients` |

```bash
curl -X POST http://127.0.0.1:5001/cost -H "Content-Type: application/json" -d "{\"ingredients\": [\"200 g paneer\", \"2 onions\"], \"servings\": 2}"
```

## Tests and evaluation

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a small sample index and a fake language model, so they need no API key.

To score real generated recipes for eight sample requests (needs an API key):

```bash
python -m scripts.evaluate
```

| Metric | What it measures |
|---|---|
| Ingredient grounding | Share of ingredients found in the source recipes or your kitchen |
| Query relevance | Text similarity between the request and the recipe |
| Retrieval precision | Share of source recipes with at least 3 ingredients in common |
| Pantry usage | Share of your ingredients that the recipe uses |

These are inspired by [RAGAS](https://docs.ragas.io/) but calculated directly, without a second language model.

## Project structure

```
app/          Gradio web app, Flask API, photo recognition
retrieval/    Query parsing, keyword and semantic search, reranking
generation/   Groq client, prompts, recipe parsing
enrichment/   Diet rules, substitutes, cost, recipe score
evaluation/   Quality metrics
scripts/      Download data, build the index, run the evaluation
tests/        Automated tests
config.py     Paths, models and settings
```

## Limitations

- Prices are rough 2024 figures entered by hand.
- Diet checks look for known ingredient words. They cannot verify brands, hidden ingredients or halal certification, so check labels if you have an allergy or a strict diet.
- The recipe score is a rule-based guide, not a taste prediction.
- Photo recognition covers 30 dishes. It named 100 of 110 test photos correctly, across nine of those dishes.

## Data credits

- **Recipes:** [6000+ Indian Food Recipes Dataset](https://data.mendeley.com/datasets/xsphgmmh7b/1) by Kanishka Jain, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), collected from [Archana's Kitchen](https://www.archanaskitchen.com/). The build script removes untranslated, very short and duplicate recipes. The dataset is downloaded, not included here.
- **Flavour data:** [FlavorDB](https://cosylab.iiitd.edu.in/flavordb/).
