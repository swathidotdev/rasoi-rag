"""ChromaDB vector store for semantic search."""
import logging

import chromadb
import pandas as pd

from config import CHROMA_COLLECTION, CHROMA_DB_PATH, EMBED_BATCH_SIZE

log = logging.getLogger(__name__)


def build_vector_store(df: pd.DataFrame, embedder) -> chromadb.Collection:
    """Embed the 'document' column. Replaces any existing collection."""
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    if CHROMA_COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(CHROMA_COLLECTION)
    collection = client.create_collection(CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"})

    documents = df["document"].tolist()
    for start in range(0, len(documents), EMBED_BATCH_SIZE):
        batch = documents[start:start + EMBED_BATCH_SIZE]
        vectors = embedder.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        collection.add(
            ids=[f"recipe_{start + i}" for i in range(len(batch))],
            embeddings=vectors.tolist(),
        )
        log.info("Embedded %d/%d recipes", start + len(batch), len(documents))
    return collection


def load_vector_store() -> chromadb.Collection:
    return chromadb.PersistentClient(path=CHROMA_DB_PATH).get_collection(CHROMA_COLLECTION)


def query_dense(collection, embedder, query: str, n_results: int = 50) -> list[int]:
    """Row numbers of the most similar recipes, best first."""
    vector = embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)
    result = collection.query(
        query_embeddings=vector.tolist(),
        n_results=min(n_results, collection.count()),
        include=[],
    )
    return [int(item.split("_")[1]) for item in result["ids"][0]]
