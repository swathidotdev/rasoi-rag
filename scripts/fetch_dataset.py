"""Download the recipe dataset and check that it is the exact file we expect.

Usage: python -m scripts.fetch_dataset
"""
import hashlib
import os
import sys

from config import CSV_PATH, DATASET_SHA256, DATASET_URL

import requests


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_dataset() -> str:
    """Return the CSV path, downloading it (24 MB) if it is not there yet."""
    if os.path.exists(CSV_PATH):
        if _sha256(CSV_PATH) == DATASET_SHA256:
            print(f"Dataset already downloaded: {CSV_PATH}")
            return CSV_PATH
        raise RuntimeError(
            f"{CSV_PATH} is not the expected file. Move it away and run this again."
        )

    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    partial = CSV_PATH + ".part"
    print("Downloading the Indian recipes dataset (24 MB)...")
    with requests.get(DATASET_URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(partial, "wb") as f:
            for chunk in response.iter_content(1 << 20):
                f.write(chunk)
    if _sha256(partial) != DATASET_SHA256:
        os.remove(partial)
        raise RuntimeError("The download was incomplete or changed. Please try again.")
    os.replace(partial, CSV_PATH)
    print(f"Saved to {CSV_PATH}")
    return CSV_PATH


if __name__ == "__main__":
    try:
        fetch_dataset()
    except (RuntimeError, requests.RequestException) as error:
        sys.exit(f"Could not get the dataset: {error}")
