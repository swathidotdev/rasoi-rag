"""Rebuild enrichment/data/flavordb.json from FlavorDB.

Usage: python -m scripts.fetch_flavordb

You do not normally need this: the result is already in the repository. Takes
several minutes and replaces the existing file only if it succeeds.
"""
import json
import sys
import time

import requests

from enrichment.substitution_model import FLAVORDB_PATH

BASE_URL = "https://cosylab.iiitd.edu.in/flavordb/entities_json?id={}"


def main() -> None:
    entries = []
    for number in range(1, 1000):  # some ids do not exist
        try:
            response = requests.get(BASE_URL.format(number), timeout=5)
            if response.ok:
                data = response.json()
                entries.append({
                    "id": number,
                    "name": data.get("entity_alias_readable", ""),
                    "category": data.get("category", ""),
                    "flavor_molecules": [m["common_name"] for m in data.get("molecules", [])],
                })
        except (requests.RequestException, ValueError, KeyError) as error:
            print(f"Skipped {number}: {error}")
        time.sleep(0.2)  # be polite to the server
    if len(entries) < 900:
        sys.exit(f"Only {len(entries)} ingredients were fetched, so the file was not changed.")
    with open(FLAVORDB_PATH, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)
    print(f"Saved {len(entries)} ingredients.")


if __name__ == "__main__":
    main()
