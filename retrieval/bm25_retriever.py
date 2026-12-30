"""BM25 keyword index."""
import pickle
import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from config import BM25_INDEX_PATH


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_bm25_index(df: pd.DataFrame) -> BM25Okapi:
    """Index the 'document' column and save the result."""
    bm25 = BM25Okapi([tokenize(doc) for doc in df["document"]])
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25, f)
    return bm25


def load_bm25_index() -> BM25Okapi:
    # Pickle can run code when loaded, so only open index files you built yourself.
    with open(BM25_INDEX_PATH, "rb") as f:
        return pickle.load(f)


def query_bm25(bm25: BM25Okapi, query: str, n_results: int = 50) -> list[int]:
    """Row numbers of the best matches. Recipes sharing no words are left out."""
    scores = bm25.get_scores(tokenize(query))
    top = np.argsort(-scores, kind="stable")[:n_results]
    return [int(i) for i in top if scores[i] > 0]
