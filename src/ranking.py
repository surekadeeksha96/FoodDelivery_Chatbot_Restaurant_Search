"""
Stage 4: rank candidates by combining structured signals (rating, distance)
with the dish-sentiment signal from aspect mining.

Rating and dish-sentiment alone can both be misleading in isolation: a
4.5-star business might have mediocre pad thai but great everything else,
while a 4.0-star hole-in-the-wall might have the best pad thai in the
radius. Blending both is the point.
"""
import math
from typing import Optional

from . import config
from .schemas import AspectSummary, Business, RankedResult


def _normalize_rating(stars: float) -> float:
    return (stars - 1) / 4  # 1-5 stars -> 0-1


def _normalize_distance(distance_km: float, radius_km: float) -> float:
    if distance_km is None or (isinstance(distance_km, float) and math.isnan(distance_km)):
        return 0.5  # neutral if unknown
    return max(0.0, 1 - (distance_km / max(radius_km, 0.01)))


def _normalize_sentiment(score: float) -> float:
    return (score + 1) / 2  # -1..1 -> 0..1


def rank_candidates(
    candidates: list[tuple[Business, float]],
    aspect_summaries: dict[str, AspectSummary],
    radius_km_max: float,
    top_k: Optional[int] = None,
) -> list[RankedResult]:
    top_k = top_k or config.TOP_K_RESULTS
    results = []

    for business, distance_km in candidates:
        summary = aspect_summaries.get(business.business_id)
        if summary is None:
            continue

        score = (
            config.WEIGHT_RATING * _normalize_rating(business.stars)
            + config.WEIGHT_DISTANCE * _normalize_distance(distance_km, radius_km_max)
            + config.WEIGHT_DISH_SENTIMENT * _normalize_sentiment(summary.dish_sentiment_score)
        )

        results.append(RankedResult(
            business=business,
            aspect_summary=summary,
            final_score=score,
            distance_km=distance_km,
        ))

    results.sort(key=lambda r: r.final_score, reverse=True)
    return results[:top_k]
