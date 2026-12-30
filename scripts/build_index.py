"""Build the recipe index. Run once before starting the app.

Usage: python -m scripts.build_index

Downloads the dataset if needed, cleans it, then builds the keyword (BM25) and
vector (ChromaDB) indexes.
"""
import logging
import os
import re
import sys
import time

from config import BASE_DIR, DATAFRAME_PATH, MIN_INGREDIENTS

import pandas as pd
import requests

_DEVANAGARI = r"[\u0900-\u097F]"


def _split_ingredients(text: str) -> list[str]:
    """Split on commas, but not on commas inside brackets."""
    parts = re.split(r",(?![^()]*\))", text)
    return [re.sub(r"\s+", " ", p).strip() for p in parts if p.strip()]


def clean_recipes(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep complete English recipes and add the text used for search and prompts."""
    df = pd.DataFrame({
        "title": raw["TranslatedRecipeName"],
        "ingredients": raw["TranslatedIngredients"],
        "directions": raw["TranslatedInstructions"],
        "cuisine": raw["Cuisine"],
        "course": raw["Course"],
        "url": raw["URL"],
    }).dropna(subset=["title", "ingredients", "directions"])

    # Some rows were never translated from Hindi.
    text = df["title"] + df["ingredients"] + df["directions"]
    df = df[~text.str.contains(_DEVANAGARI)]

    for column in ("title", "directions"):
        df[column] = df[column].str.replace(r"\s+", " ", regex=True).str.strip()
    # Steps are often run together: "keep aside.In a pan" -> "keep aside. In a pan"
    df["directions"] = df["directions"].str.replace(r"([a-z)])\.([A-Z])", r"\1. \2", regex=True)
    df["ingredients"] = df["ingredients"].map(_split_ingredients)
    df = df[df["ingredients"].map(len) >= MIN_INGREDIENTS]
    df = df.drop_duplicates(subset="title").reset_index(drop=True)

    ingredients = df["ingredients"].map(", ".join)
    df["document"] = (
        df["title"] + ". " + df["cuisine"] + ". " + df["course"] + ". "
        + ingredients + ". " + df["directions"].str[:300]
    )
    df["full_text"] = (
        "Title: " + df["title"] + "\nIngredients: " + ingredients
        + "\nInstructions: " + df["directions"]
    )
    return df


def build_index(raw: pd.DataFrame) -> int:
    """Clean the recipes, write every index file, and return the recipe count."""
    from retrieval.bm25_retriever import build_bm25_index
    from retrieval.embedder import load_embedder
    from retrieval.vector_store import build_vector_store

    os.makedirs(BASE_DIR, exist_ok=True)
    df = clean_recipes(raw)
    if df.empty:
        raise RuntimeError("no usable recipes were found in the dataset")
    print(f"Kept {len(df)} of {len(raw)} recipes after cleaning.")
    df.to_parquet(DATAFRAME_PATH, index=False)
    build_bm25_index(df)
    print("Keyword index built. Embedding recipes...")
    build_vector_store(df, load_embedder())
    return len(df)


def main() -> None:
    from scripts.fetch_dataset import fetch_dataset

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    start = time.time()
    try:
        count = build_index(pd.read_csv(fetch_dataset()))
    except (RuntimeError, requests.RequestException) as error:
        sys.exit(f"Index build failed: {error}")
    print(f"\nDone: {count} recipes indexed in {time.time() - start:.0f}s. Files are in {BASE_DIR}")
    print("Start the app with:  python -m app.gradio_app")


if __name__ == "__main__":
    main()
