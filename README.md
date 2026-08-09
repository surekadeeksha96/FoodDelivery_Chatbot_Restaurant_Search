# Dish-Aware Dining Chatbot (Zomato/Swiggy-style RAG)

A production-style Retrieval-Augmented recommendation pipeline that answers
natural-language dining queries -- *"Find me a highly rated thai place
within 7km"* or *"Chola bhatura place with 4+ rating within 2km"* -- by
combining structured filtering (location, cuisine, rating) with **dish-level
sentiment mining** grounded in real review text, rather than just averaging
star ratings.

Built on the Yelp Open Dataset (businesses + reviews) as a stand-in for a
Zomato/Swiggy-style catalog.

## Why this exists

Star ratings alone are a weak signal for "is the pad thai here actually
good?" A 4.5-star restaurant can have mediocre noodles, and a 4.0-star
hole-in-the-wall can have the best pad thai in a 5km radius. This project
digs into the review *text* itself to answer dish-specific questions,
while staying grounded -- every claim the chatbot makes is traceable back
to a real review snippet, not invented by the LLM.

## How it works

The pipeline is five stages, each independently testable:

| # | Stage | Module | What it does |
|---|-------|--------|---------------|
| 1 | Query parsing | `src/query_parser.py` | LLM extracts structured slots (dish terms, cuisine, radius, min rating) from the free-text query |
| 2 | Retrieval | `src/retrieval.py` | Cheap pandas filtering on rating / cuisine / haversine distance -- no embeddings or LLM calls yet, keeps cost bounded |
| 2.5 | Freshness | `src/freshness.py` | Restricts aspect mining to recent reviews, widening the lookback window (3 -> 6 -> 9 months) only if there isn't enough signal |
| 3 | Aspect mining | `src/aspect_mining.py` | The core differentiator: finds dish-specific sentences per review and scores their sentiment. Two swappable backends -- see below |
| 4 | Ranking | `src/ranking.py` | Blends normalized rating, distance, and dish-sentiment into one score (weights in `src/config.py`) |
| 5 | Response generation | `src/response_generator.py` | LLM writes the final natural-language recommendation, constrained to only use the extracted snippets (no hallucinated claims) |

`src/pipeline.py` (`run_pipeline`) wires all five stages together and adds
a sixth cross-cutting concern:

- **Incremental query cache** (`src/query_cache.py`) -- if a follow-up
  query in the same session is a strict superset of the previous one (e.g.
  radius 2km -> 3km, same location/cuisine), previously mined aspect
  summaries are reused and only the newly-added businesses get mined.
  Retrieval always re-runs fresh since it's cheap; only the expensive
  aspect-mining stage is skipped for unchanged candidates.

### Two aspect-mining backends

Configurable via `ASPECT_MINING_MODE` in `src/config.py` / env var:

- **`hybrid`** (default) -- sentence-embedding cosine similarity
  (`sentence-transformers/all-MiniLM-L6-v2`) to match review sentences
  against the requested dish, plus VADER for lexicon-based sentiment.
  Fast, cheap, no LLM calls -- good for scanning many reviews per business.
- **`llm`** -- few-shot LLM extraction per review. More accurate on
  negation/sarcasm/implicit mentions, costs tokens. Useful as an accuracy
  ceiling to benchmark the cheap path against.

Both backends return the same `AspectSummary` shape, so ranking and
response generation don't need to know which one ran.

### Ranking

Final score is a weighted blend (weights sum to 1.0, tunable in
`src/config.py`):

```
score = 0.30 * normalized_rating
      + 0.15 * normalized_distance
      + 0.55 * normalized_dish_sentiment
```

Dish sentiment gets the largest weight deliberately -- it's the signal
that's actually query-specific; rating and distance are commodity filters
most dining apps already offer.

### Confidence-weighted (Bayesian) scoring

To stop a dish with 1-2 glowing mentions from outranking one with 50
consistently-good mentions, both the business's overall rating and each
dish's mined sentiment score are meant to be shrunk toward a prior mean
using IMDb-style Bayesian shrinkage:

```
bayesian_score = (n / (n + M)) * raw_score + (M / (n + M)) * C
```

where `C` is the dataset-wide prior mean and `M` is how many
vote-equivalents of "weight" the prior gets. Constants live in
`src/config.py` (`BAYESIAN_PRIOR_MEAN`, `BAYESIAN_MIN_VOTES`). The
`DishScore` dataclass in `src/schemas.py` carries both `raw_score_0_5` and
`bayesian_score_0_5` so this can be wired into `ranking.py` for the
multi-dish case.

## Project layout

```
zomato-style-dining-rag/
├── main.py                    # CLI entry point
├── requirements.txt
├── .env.example
├── data/
│   └── processed/             # businesses.jsonl, reviews.jsonl go here
├── eval/                      # labeled_dish_snippets.jsonl for the eval harness
└── src/
    ├── config.py              # every tunable constant, in one place
    ├── schemas.py             # shared dataclasses (ParsedQuery, Business, AspectSummary, RankedResult, ...)
    ├── llm_client.py          # thin OpenAI-compatible client wrapper
    ├── data_loader.py         # load + validate businesses.jsonl / reviews.jsonl
    ├── query_parser.py        # stage 1
    ├── distance.py            # haversine helper
    ├── retrieval.py           # stage 2
    ├── freshness.py           # stage 2.5
    ├── aspect_mining.py       # stage 3 (hybrid + LLM backends)
    ├── query_cache.py         # incremental cache across a session
    ├── ranking.py             # stage 4
    ├── response_generator.py  # stage 5
    └── pipeline.py            # orchestrates stages 1-5 + cache
```

## Setup

```bash
git clone <this-repo>
cd zomato-style-dining-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in LLM_API_KEY
```

Drop `businesses.jsonl` and `reviews.jsonl` (Yelp Open Dataset format, or
any dataset with the same columns) into `data/processed/`, or point
`DINING_DATA_DIR` at wherever they live.

Expected columns:
- `businesses.jsonl`: `business_id, name, latitude, longitude, stars, review_count, categories`
- `reviews.jsonl`: `review_id, business_id, stars, text` (+ optional `date` for freshness filtering)

## Usage

```bash
python main.py "Find me a highly rated thai place within 7km" --lat 39.935106 --lon -75.160611
```

```python
from src.data_loader import load_businesses, load_reviews
from src.pipeline import run_pipeline

df_business = load_businesses()
df_reviews = load_reviews()

result = run_pipeline(
    "Find me a Chola Bhatura place with 4+ rating within 2km",
    df_business, df_reviews,
    user_lat=28.6139, user_lon=77.2090,
)
print(result)
```

## Status / roadmap

This repo currently contains the core recommendation pipeline (stages
1-5 + caching), extracted and cleaned up from the original prototyping
notebook. Planned next:
- FastAPI service wrapping `run_pipeline` for HTTP access
- Streamlit front-end for interactive querying
- RAGAS-based evaluation harness against `eval/labeled_dish_snippets.jsonl`
- Multi-dish ranking (`MIN_INDIVIDUAL_DISH_SCORE` gating, already
  configured but not yet wired into `ranking.py`)

## A note on the source notebook

This code was refactored out of an exploratory Colab notebook into proper
importable modules (fixing a few bugs picked up along the way: the
retrieval stage now actually uses the DataFrame passed to it rather than a
module-level global, `LLMClient` instances passed into stage functions are
now respected instead of silently re-created, and `ParsedQuery`/
`RankedResult` gained the `radius_km_min` / `distance_km` fields other
parts of the pipeline already assumed existed).

**Security note:** the original notebook had a live API key hard-coded in
a cell. That key is not included anywhere in this repo -- it should be
treated as compromised and rotated, and going forward the key should only
ever be set via the `LLM_API_KEY` environment variable (see
`.env.example`), never committed to source control.
