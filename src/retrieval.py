"""
Stage 2: filter businesses on structured fields only.

This is intentionally cheap (pandas boolean filtering) -- no embeddings,
no LLM calls. Aspect mining only runs on whatever survives this stage,
which is what keeps per-query LLM/embedding cost bounded.
"""
import pandas as pd

from . import config
from .distance import haversine_km
from .schemas import Business, ParsedQuery


def retrieve_candidates(businesses_df: pd.DataFrame, query: ParsedQuery) -> list[tuple[Business, float]]:
    """Returns list of (Business, distance_km), filtered + sorted by distance."""
    df = businesses_df.copy()

    df = df[df["stars"] >= query.min_rating]

    if query.cuisine_terms:
        terms = [t.lower() for t in query.cuisine_terms]
        df = df[df["categories"].apply(
            lambda cats: any(t in " ".join(cats).lower() for t in terms)
        )]

    if query.user_lat is not None and query.user_lon is not None:
        df["_distance_km"] = df.apply(
            lambda r: haversine_km(query.user_lat, query.user_lon, r["latitude"], r["longitude"]),
            axis=1,
        )
        df = df[df["_distance_km"] <= query.radius_km_max]
        if query.radius_km_min:
            df = df[df["_distance_km"] >= query.radius_km_min]
        df = df.sort_values("_distance_km")
    else:
        # no user location given -- can't filter/sort by distance, keep all
        df["_distance_km"] = float("nan")

    df = df.head(config.MAX_CANDIDATE_BUSINESSES)

    results = []
    for _, row in df.iterrows():
        biz = Business(
            business_id=row["business_id"],
            name=row["name"],
            lat=row["latitude"],
            lon=row["longitude"],
            stars=row["stars"],
            review_count=row["review_count"],
            categories=row["categories"],
            address=row.get("address", ""),
        )
        results.append((biz, row["_distance_km"]))
    return results
