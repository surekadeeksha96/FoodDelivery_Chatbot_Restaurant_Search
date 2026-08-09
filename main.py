"""
CLI entry point for the dish-aware dining chatbot.

Usage:
    python main.py "Find me a highly rated thai place within 7km" --lat 39.935106 --lon -75.160611

Requires businesses.jsonl / reviews.jsonl under data/processed/ (or set
DINING_DATA_DIR), and an LLM API key set on the environment variable named
by src/config.py:LLM_API_KEY_ENV_VAR (default: LLM_API_KEY).
"""
import argparse
import json

from src.data_loader import load_businesses, load_reviews
from src.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="Dish-aware dining chatbot")
    parser.add_argument("query", type=str, help="Natural-language dining query")
    parser.add_argument("--lat", type=float, default=None, help="User latitude")
    parser.add_argument("--lon", type=float, default=None, help="User longitude")
    parser.add_argument("--session", type=str, default="default", help="Session id for query caching")
    parser.add_argument("--no-cache", action="store_true", help="Disable incremental query cache")
    args = parser.parse_args()

    df_business = load_businesses()
    df_reviews = load_reviews()

    result = run_pipeline(
        args.query,
        df_business,
        df_reviews,
        user_lat=args.lat,
        user_lon=args.lon,
        session_id=args.session,
        use_cache=not args.no_cache,
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
