"""Loads the MiniLM sentence embedder once and shares it across the project."""
import logging
from functools import lru_cache

from config import EMBEDDING_MODEL  # import config before torch, see config.py

import torch
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def load_embedder() -> SentenceTransformer:
    device = pick_device()
    log.info("Loading embedding model %s on %s", EMBEDDING_MODEL, device)
    return SentenceTransformer(EMBEDDING_MODEL, device=device)
