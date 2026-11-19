"""Acquire the FAOSTAT wheat yield series and NASA POWER climate snapshots."""

import hashlib
import json
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
SITES = {
    "Algeria": (36.18, 5.41), "Egypt": (31.10, 30.95),
    "Morocco": (32.35, -6.68), "Tunisia": (36.50, 9.07),
}
YIELD_URL = "https://ourworldindata.org/grapher/wheat-yields.csv"
METADATA_URL = "https://ourworldindata.org/grapher/wheat-yields.metadata.json"
POWER = "https://power.larc.nasa.gov/api/temporal/monthly/point"


def acquire():
    RAW.mkdir(parents=True, exist_ok=True)
    recipes = {
        "wheat.csv": (YIELD_URL, {}), "yield-metadata.json": (METADATA_URL, {}),
        **{
            f"{site.lower()}.json": (POWER, {
                "parameters": "PRECTOTCORR,T2M", "community": "AG", "start": 1981,
                "end": 2023, "longitude": lon, "latitude": lat, "format": "JSON",
            }) for site, (lat, lon) in SITES.items()
        },
    }
    manifest = ROOT / "data/source-manifest.json"
    pinned = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    records = {}
    with requests.Session() as client:
        for name, (url, query) in recipes.items():
            path = RAW / name
            if not path.is_file():
                answer = client.get(url, params=query, timeout=(12, 90))
                answer.raise_for_status()
                stage = path.with_suffix(".tmp")
                stage.write_bytes(answer.content)
                stage.replace(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if name in pinned and pinned[name]["sha256"] != digest:
                raise ValueError(f"Source changed: {name}. Retain the pinned source or revalidate a new snapshot.")
            records[name] = {"url": url, "query": query, "sha256": digest, "bytes": path.stat().st_size}
            print(name, path.stat().st_size, flush=True)
    if not pinned:
        manifest.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return records


if __name__ == "__main__":
    acquire()
