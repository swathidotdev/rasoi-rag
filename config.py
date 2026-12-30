"""Central configuration: paths, dataset source, model names and tuning values.

Every other module imports this first, so it also loads `.env` and fixes an
import-order problem (see below).
"""
import os

# Keep this import here. On Windows with Python 3.13, importing torch before
# pyarrow can crash the interpreter. Loading pandas/pyarrow first avoids it.
import pandas  # noqa: F401
import pyarrow  # noqa: F401
from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR = os.environ.get("RECIPE_BASE_DIR") or os.path.join(PROJECT_ROOT, "data")

CSV_PATH          = os.path.join(BASE_DIR, "IndianFoodDatasetCSV.csv")
DATAFRAME_PATH    = os.path.join(BASE_DIR, "recipes_clean.parquet")
BM25_INDEX_PATH   = os.path.join(BASE_DIR, "bm25_index.pkl")
CHROMA_DB_PATH    = os.path.join(BASE_DIR, "chroma_db")
EVAL_RESULTS_PATH = os.path.join(BASE_DIR, "eval_results.csv")

# ── Dataset ───────────────────────────────────────────────────
# "6000+ Indian Food Recipes Dataset", Kanishka Jain, CC BY 4.0
# https://data.mendeley.com/datasets/xsphgmmh7b/1
# Mendeley blocks scripted downloads, so we use a mirror pinned to one revision
# and check it against the SHA-256 that Mendeley publishes for the original.
DATASET_URL = (
    "https://huggingface.co/datasets/nf-analyst/indian_recipe/resolve/"
    "3c735a1ab0fefbe6266f5cd51c686d237cbccdd4/IndianFoodDatasetCSV.csv"
)
DATASET_SHA256 = "273f8d45f41aca9af0396dda07af137c68c7387a1506992904144b944c4346be"
MIN_INGREDIENTS = 3

# ── Models ────────────────────────────────────────────────────
EMBEDDING_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL    = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CLIP_MODEL        = "openai/clip-vit-base-patch32"
CHROMA_COLLECTION = "recipes"

GROQ_MODEL = os.environ.get("GROQ_MODEL") or "openai/gpt-oss-20b"

# ── Retrieval ─────────────────────────────────────────────────
EMBED_BATCH_SIZE = 256
BM25_CANDIDATES  = 50    # try 30-100
DENSE_CANDIDATES = 50    # try 30-100
RRF_K            = 60    # try 10-120
TOP_K            = 5     # try 3-10
USE_RERANKER     = True  # set False to compare without reranking
RERANK_TOP_N     = 15    # candidates passed to the cross-encoder

# ── Evaluation ────────────────────────────────────────────────
METRIC_WEIGHTS = {
    "ingredient_grounding": 0.35,
    "query_relevance":      0.30,
    "retrieval_precision":  0.20,
    "pantry_usage":         0.15,
}
# Targets chosen for this project; they are not an external benchmark.
METRIC_TARGETS = {
    "ingredient_grounding": 0.70,
    "query_relevance":      0.75,
    "retrieval_precision":  0.65,
    "pantry_usage":         0.65,
}
OVERLAP_THRESHOLD = 3    # shared ingredients for a retrieved recipe to count as relevant

# ── Servers ───────────────────────────────────────────────────
# A public gradio.live link lets anyone use your Groq quota, so it is opt-in.
GRADIO_SHARE = os.environ.get("GRADIO_SHARE", "").strip().lower() in {"1", "true", "yes"}
API_PORT = 5001
