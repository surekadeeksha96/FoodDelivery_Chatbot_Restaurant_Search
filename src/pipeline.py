"""
End-to-end orchestration: query -> parse -> retrieve -> (cache-aware)
aspect mine -> rank -> generate response.
"""
from typing import Optional

import pandas as pd

from . import config
from .aspect_mining import mine_aspects
from .freshness import fetch_fresh_reviews
from .llm_client import LLMClient
from .query_cache import CacheEntry, PipelineCache, diff_query
from .query_parser import parse_query
from .ranking import rank_candidates
from .response_generator import generate_response
from .retrieval import retrieve_candidates

_cache = PipelineCache()


def reviews_for_business(reviews_df: pd.DataFrame, business_id: str, limit: Optional[int] = None) -> list[dict]:
    subset = reviews_df[reviews_df["business_id"] == business_id]
    if limit:
        subset = subset.head(limit)
    return subset.to_dict("records")


def run_pipeline(raw_query: str, df_business: pd.DataFrame, df_reviews: pd.DataFrame,
                  user_lat: Optional[float] = None, user_lon: Optional[float] = None,
                  session_id: str = "default", use_cache: bool = True) -> dict:
    llm = LLMClient()

    parsed = parse_query(raw_query, user_lat=user_lat, user_lon=user_lon, llm=llm)

    use_cache = use_cache and config.ENABLE_QUERY_CACHE
    prev = _cache.get(session_id) if use_cache else None
    delta = diff_query(prev.parsed_query, parsed) if prev else None
    can_reuse = bool(prev and delta and delta.reusable)

    candidates = retrieve_candidates(df_business, parsed)
    candidate_ids = {b.business_id for b, _ in candidates}

    if can_reuse and delta.new_dish_terms:
        can_reuse = False  # dish set changed -- this model can't merge partial dish deltas

    if can_reuse:
        reused_ids = set(prev.candidates.keys()) & candidate_ids
        brand_new_ids = candidate_ids - reused_ids
        print(f"[cache] reusing {len(reused_ids)}, mining {len(brand_new_ids)} new")
    else:
        reused_ids, brand_new_ids = set(), candidate_ids
        if prev and delta:
            print(f"[cache] full recompute -- {delta.reason}")

    aspect_summaries = {bid: prev.aspect_summaries[bid] for bid in reused_ids} if prev else {}

    window_months = prev.freshness_window_months if (prev and can_reuse) else -1
    if brand_new_ids:
        fresh_reviews_df, window_months = fetch_fresh_reviews(df_reviews, brand_new_ids)
        print(f"[freshness] {window_months if window_months >= 0 else 'all-time'} month window, "
              f"{len(fresh_reviews_df)} reviews")
        for bid in brand_new_ids:
            biz_reviews = reviews_for_business(fresh_reviews_df, bid, limit=config.MAX_REVIEWS_PER_BUSINESS)
            aspect_summaries[bid] = mine_aspects(bid, biz_reviews, parsed.dish_terms, llm=llm)

    if use_cache:
        _cache.set(session_id, CacheEntry(
            parsed_query=parsed,
            candidates={b.business_id: (b, d) for b, d in candidates},
            aspect_summaries=aspect_summaries,
            freshness_window_months=window_months,
        ))

    ranked = rank_candidates(
        candidates, aspect_summaries,
        radius_km_max=parsed.radius_km_max,
    )

    if not ranked:
        return {"recommendations": [], "note": "No restaurants matched the given filters."}

    return generate_response(raw_query, parsed.dish_terms, ranked, llm=llm)
