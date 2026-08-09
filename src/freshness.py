"""
Stage 2.5: restrict aspect mining to RECENT reviews for the candidate set,
widening the lookback window in steps only if there isn't enough signal yet.

Rationale: a 2-year-old "amazing pad thai" review says little about whether
that's still true today (menu, chef, and quality drift). But being too
strict (always 3 months) starves aspect_mining of signal for lower-traffic
restaurants. So: try 3 months -> 6 -> 9 (config.FRESHNESS_WINDOWS_MONTHS),
stopping as soon as there's "enough" review volume
(config.MIN_FRESH_REVIEWS_TOTAL) across the WHOLE candidate set, capped at
the widest configured window either way.

This only touches which reviews aspect_mining sees -- it runs AFTER
retrieval (stage 2) and has no effect on which businesses are candidates.
"""
import pandas as pd

from . import config


def fetch_fresh_reviews(reviews_df: pd.DataFrame, candidate_ids: set,
                         as_of: pd.Timestamp = None) -> tuple[pd.DataFrame, int]:
    """
    Returns (fresh_reviews_df, window_months_used).

    window_months_used is -1 if the dataset has no "date" column at all
    (freshness filtering skipped entirely -- every review for the candidate
    set is returned, same as before this feature existed).
    """
    pool = reviews_df[reviews_df["business_id"].isin(candidate_ids)]

    if "date" not in reviews_df.columns:
        return pool, -1

    as_of = as_of or pd.Timestamp.now()
    pool = pool.dropna(subset=["date"])

    windows = config.FRESHNESS_WINDOWS_MONTHS
    subset = pool
    for i, months in enumerate(windows):
        cutoff = as_of - pd.DateOffset(months=months)
        subset = pool[pool["date"] >= cutoff]
        is_widest = i == len(windows) - 1
        if len(subset) >= config.MIN_FRESH_REVIEWS_TOTAL or is_widest:
            return subset, months

    return subset, windows[-1]  # unreachable safety net
