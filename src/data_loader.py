"""Load and validate the businesses / reviews datasets (Yelp-style JSONL)."""
import json
from pathlib import Path

import pandas as pd

from . import config


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected data file at {path}. Set the DINING_DATA_DIR env var, "
            f"or drop businesses.jsonl / reviews.jsonl into data/processed/."
        )
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_businesses() -> pd.DataFrame:
    records = _read_jsonl(config.BUSINESSES_PATH)
    df = pd.DataFrame(records)
    required = {"business_id", "name", "latitude", "longitude", "stars",
                "review_count", "categories"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"businesses.jsonl is missing expected columns: {missing}")
    # normalize categories to a list[str]
    if df["categories"].apply(lambda c: isinstance(c, str)).any():
        df["categories"] = df["categories"].apply(
            lambda c: [x.strip() for x in c.split(",")] if isinstance(c, str) else c
        )
    return df


def load_reviews() -> pd.DataFrame:
    records = _read_jsonl(config.REVIEWS_PATH)
    df = pd.DataFrame(records)
    required = {"review_id", "business_id", "stars", "text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"reviews.jsonl is missing expected columns: {missing}")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df
