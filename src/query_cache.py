"""
Incremental caching across queries in the same session.

The expensive stage in this pipeline is aspect_mining (LLM calls or
sentence-embedding passes per review). Retrieval (stage 2, pandas
filtering) is cheap. So the caching strategy is: ALWAYS re-run retrieval
fresh against the new query (it's nearly free and keeps results correct),
but only re-run aspect_mining for businesses/dishes that are actually NEW
relative to the previous query -- reuse mined results for everything else.

Example: radius 2km -> 3km. Businesses already inside 2km keep their
cached aspect-mining results untouched; only the businesses that newly
appear in the 2-3km ring get mined. Ranking + response generation still
run over the FULL combined candidate set every time (they have to -- the
answer changes when the candidate pool changes), but those stages are
cheap/necessary regardless.

diff_query() decides whether the new query is a strict SUPERSET of the
previous one -- i.e. every business that qualified before still qualifies
now. This holds when, versus the previous query:
  - user_lat / user_lon are unchanged
  - cuisine_terms are unchanged
  - radius_km_min only shrank (or stayed the same) and radius_km_max only
    grew (or stayed the same)
  - min_rating only shrank (or stayed the same) (relaxing a rating filter
    can only ADD businesses, never remove ones that already qualified)
  - dish_terms only grew (existing dish terms are a subset of the new ones)

If any of those don't hold, it's not a clean superset (e.g. the person
narrowed the radius, raised the rating bar, changed cuisine, or moved
location) and we fall back to a full recompute rather than risk serving a
stale/incorrect candidate set.

Scope/limits, worth being upfront about:
  - This is a SINGLE-SLOT, in-memory cache per session_id, not a proper
    cache with eviction/TTL -- fine for a demo/single-user CLI, but a real
    multi-user deployment would back this with Redis (or similar), keyed
    by session_id, with a TTL so stale mined-review data doesn't linger
    forever.
  - The freshness window (src/freshness.py) is NOT diffed -- brand-new
    businesses always get a fresh freshness-window lookup rather than
    inheriting the previous window, to avoid subtly stale review sets.
"""
from dataclasses import dataclass, field
from typing import Optional

from .schemas import AspectSummary, Business, ParsedQuery


@dataclass
class CacheEntry:
    parsed_query: ParsedQuery
    # business_id -> (Business, distance_km)
    candidates: dict = field(default_factory=dict)
    # business_id -> AspectSummary
    aspect_summaries: dict = field(default_factory=dict)
    freshness_window_months: int = -1


@dataclass
class QueryDelta:
    reusable: bool
    new_dish_terms: list = field(default_factory=list)   # dishes not mined last time
    reason: str = ""                                       # why NOT reusable, for logging/debugging


def diff_query(old: ParsedQuery, new: ParsedQuery) -> QueryDelta:
    if old.user_lat != new.user_lat or old.user_lon != new.user_lon:
        return QueryDelta(reusable=False, reason="location changed")
    if set(old.cuisine_terms) != set(new.cuisine_terms):
        return QueryDelta(reusable=False, reason="cuisine filter changed")
    if new.radius_km_min > old.radius_km_min:
        return QueryDelta(reusable=False, reason="radius_km_min increased -- not a superset")
    if new.radius_km_max < old.radius_km_max:
        return QueryDelta(reusable=False, reason="radius_km_max decreased -- not a superset")
    if new.min_rating > old.min_rating:
        return QueryDelta(reusable=False, reason="min_rating increased -- not a superset")
    if not set(old.dish_terms) <= set(new.dish_terms):
        return QueryDelta(reusable=False, reason="a previously-requested dish was dropped")

    new_dish_terms = [d for d in new.dish_terms if d not in old.dish_terms]
    return QueryDelta(reusable=True, new_dish_terms=new_dish_terms)


class PipelineCache:
    """Single-slot-per-session in-memory cache. See module docstring for limits."""

    def __init__(self):
        self._entries: dict[str, CacheEntry] = {}

    def get(self, session_id: str = "default") -> Optional[CacheEntry]:
        return self._entries.get(session_id)

    def set(self, session_id: str, entry: CacheEntry) -> None:
        self._entries[session_id] = entry

    def clear(self, session_id: str = "default") -> None:
        self._entries.pop(session_id, None)
