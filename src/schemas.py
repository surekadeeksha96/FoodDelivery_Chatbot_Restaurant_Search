"""Shared dataclasses passed between pipeline stages."""
from dataclasses import dataclass, field
from typing import Optional

from . import config


@dataclass
class ParsedQuery:
    raw_query: str
    dish_terms: list[str]                  # e.g. ["pad thai"]
    cuisine_terms: list[str] = field(default_factory=list)
    user_lat: Optional[float] = None
    user_lon: Optional[float] = None
    radius_km_min: float = config.DEFAULT_RADIUS_KM_MIN
    radius_km_max: float = config.DEFAULT_RADIUS_KM_MAX
    min_rating: float = config.DEFAULT_MIN_RATING


@dataclass
class Business:
    business_id: str
    name: str
    lat: float
    lon: float
    stars: float
    review_count: int
    categories: list[str]
    address: str = ""


@dataclass
class DishMention:
    review_id: str
    business_id: str
    snippet: str            # the sentence/span mentioning the dish
    sentiment: str           # "positive" | "negative" | "neutral"
    sentiment_score: float   # -1..1
    similarity: float        # cosine similarity to dish query term


@dataclass
class DishScore:
    """Per-dish result -- one of these per requested dish, per business.

    raw_score_0_5 / bayesian_score_0_5 are on a 0-5 scale (same scale as
    star ratings) so MIN_INDIVIDUAL_DISH_SCORE and star ratings are directly
    comparable. bayesian_score_0_5 is the one ranking should actually use --
    it's shrunk toward config.BAYESIAN_PRIOR_MEAN when n_mentions is small,
    so a dish with 1-2 mentions doesn't look artificially great or terrible.
    """
    dish: str
    n_mentions: int
    raw_score_0_5: float
    bayesian_score_0_5: float
    positive_snippets: list[str]
    negative_snippets: list[str]


@dataclass
class AspectSummary:
    business_id: str
    dish_mentions: list[DishMention]
    dish_sentiment_score: float     # aggregated -1..1
    positive_snippets: list[str]
    negative_snippets: list[str]
    other_pros: list[str]
    other_cons: list[str]


@dataclass
class RankedResult:
    business: Business
    aspect_summary: AspectSummary
    final_score: float
    distance_km: float = float("nan")
