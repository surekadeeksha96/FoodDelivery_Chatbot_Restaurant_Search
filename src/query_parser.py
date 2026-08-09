"""
Stage 1: parse a free-text query into structured slots.

Handles:
  - condition 1: dish may be absent entirely (dish_terms = [])
  - condition 2: explicit defaults for every numeric slot (radius range,
    min_rating) so downstream stages never see a missing value
  - multiple dishes in one query (condition 3 downstream) -- dish_terms is
    always a list, never assumed to be length <= 1
"""
from typing import Optional

from . import config
from .llm_client import LLMClient
from .schemas import ParsedQuery

SYSTEM_PROMPT = """You extract structured search slots from a natural-language \
restaurant query. Return ONLY a JSON object, no prose, no markdown fences, with keys:
- dish_terms: list[str]      (specific dish names mentioned, e.g. ["pad thai", "green curry"]; \
[] if NO specific dish is mentioned -- do not guess a dish from a cuisine word)
- cuisine_terms: list[str]   (cuisine types mentioned, e.g. ["thai"]; [] if none)
- radius_km_max: number|null (maximum distance in km, e.g. "3-5 kms" -> 5, "within 5km" -> 5; \
else null)
- min_rating: number|null    (minimum star rating 1-5 if mentioned, e.g. "Find me an Italian \
place rated minimum 4 stars" -> 4, else null)

Do not invent values that are not implied by the query. A dish is a specific food item \
("pad thai", "margherita pizza"); a cuisine is a category ("thai food", "italian"). If the \
user only mentions a cuisine, leave dish_terms empty."""


def parse_query(raw_query: str, user_lat: Optional[float] = None, user_lon: Optional[float] = None,
                 llm: Optional[LLMClient] = None) -> ParsedQuery:
    llm = llm or LLMClient()
    result = llm.complete_json(SYSTEM_PROMPT, raw_query)

    dish_terms = [d.strip().lower() for d in (result.get("dish_terms") or []) if d and d.strip()]
    cuisine_terms = [c.strip().lower() for c in (result.get("cuisine_terms") or []) if c and c.strip()]

    # condition 2: every numeric slot gets an explicit default -- nothing
    # downstream (retrieval, ranking) should ever have to guess.
    radius_km_max = result.get("radius_km_max")
    radius_km_max = float(radius_km_max) if radius_km_max is not None else config.DEFAULT_RADIUS_KM_MAX

    min_rating = result.get("min_rating")
    min_rating = float(min_rating) if min_rating is not None else config.DEFAULT_MIN_RATING

    return ParsedQuery(
        raw_query=raw_query,
        dish_terms=dish_terms,                 # condition 1: may be []
        cuisine_terms=cuisine_terms,
        user_lat=user_lat,
        user_lon=user_lon,
        radius_km_min=config.DEFAULT_RADIUS_KM_MIN,
        radius_km_max=radius_km_max,
        min_rating=min_rating,
    )
