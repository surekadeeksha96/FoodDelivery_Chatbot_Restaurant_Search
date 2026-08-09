"""
Central configuration for the Dish-Aware Dining Chatbot.

Nothing in here should require code changes elsewhere when you plug in
real data -- just point DINING_DATA_DIR at wherever businesses.jsonl /
reviews.jsonl actually live.
"""
import os
from pathlib import Path

# --- Paths ----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DINING_DATA_DIR", BASE_DIR / "data" / "processed"))

BUSINESSES_PATH = DATA_DIR / "businesses.jsonl"
REVIEWS_PATH = DATA_DIR / "reviews.jsonl"

EVAL_LABELS_PATH = BASE_DIR / "eval" / "labeled_dish_snippets.jsonl"

# --- LLM client -------------------------------------------------------------
# Follows the OpenAI-compatible client pattern (base_url + API key from env).
# LLM_API_KEY_ENV_VAR is the NAME of the environment variable that holds the
# secret -- never put the key itself in this file or in source control.
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.aicredits.in/v1")
LLM_API_KEY_ENV_VAR = "LLM_API_KEY"
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

# --- Retrieval parameters ----------------------------------------------------
# "within 3-5 kms" is a RANGE, not just a ceiling -- min defaults to 0 (no
# floor) unless the query explicitly says "at least X km" / "further than X".
DEFAULT_RADIUS_KM_MIN = 0.0
DEFAULT_RADIUS_KM_MAX = 5.0
DEFAULT_MIN_RATING = 4.0
MAX_CANDIDATE_BUSINESSES = 40      # cap before aspect mining (cost control)
MAX_REVIEWS_PER_BUSINESS = 60      # cap reviews scanned per business
TOP_K_RESULTS = 5

# --- Multi-dish ranking (condition 3) ----------------------------------------
# A restaurant only "qualifies" for a multi-dish query if EVERY requested
# dish scores at least this well (on the 0-5 Bayesian-adjusted scale below).
MIN_INDIVIDUAL_DISH_SCORE = 3.5

# --- Confidence-weighted rating (condition 4) --------------------------------
# Bayesian/IMDb-style shrinkage: a rating backed by few votes gets pulled
# toward the prior mean, so a 4.6 from 50 reviews doesn't outrank a 4.3 from
# 10,000. Applied to BOTH the business's overall star rating (using
# review_count) and each dish's mined sentiment score (using n_mentions).
#   bayesian_score = (n / (n + M)) * raw_score + (M / (n + M)) * C
BAYESIAN_PRIOR_MEAN = 3.75         # C: assumed dataset-wide average rating (0-5 scale)
BAYESIAN_MIN_VOTES = 30            # M: "weight" of the prior, in vote-equivalents

# --- Review freshness (staged window widening) -------------------------------
# A 2-year-old "amazing pad thai" review says little about today's kitchen.
# Try the narrowest window first; widen only if there isn't enough signal.
# Capped at the last entry either way.
FRESHNESS_WINDOWS_MONTHS = [3, 6, 9]
MIN_FRESH_REVIEWS_TOTAL = 10        # across ALL candidates combined, before widening

# --- Incremental query cache --------------------------------------------------
# When a new query is a strict superset of the previous one (bigger radius,
# lower min_rating, more dishes, same location/cuisine), reuse previously
# mined aspect summaries instead of re-running the expensive stage-3 calls.
# See src/query_cache.py for exactly what counts as "superset".
ENABLE_QUERY_CACHE = True

# --- Aspect mining -------------------------------------------------------------
# "hybrid" = cheap embedding + sentiment path (default, fast/cheap)
# "llm"    = few-shot LLM extraction per review (more accurate, costs tokens)
ASPECT_MINING_MODE = os.environ.get("ASPECT_MINING_MODE", "hybrid")
DISH_SIMILARITY_THRESHOLD = 0.45   # cosine sim cutoff for "review mentions this dish"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# --- Ranking weights (structured signal vs dish-sentiment signal) ------------
# Sums to 1.0. Note: there's no separate "mention volume" weight -- that
# signal is already folded into bayesian_score_0_5 via BAYESIAN_MIN_VOTES
# (a dish with few mentions is pulled toward the prior automatically), so a
# standalone volume weight would double-count the same information.
WEIGHT_RATING = 0.30
WEIGHT_DISTANCE = 0.15
WEIGHT_DISH_SENTIMENT = 0.55
