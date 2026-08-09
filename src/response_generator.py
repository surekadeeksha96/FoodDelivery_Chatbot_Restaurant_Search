"""
Stage 5: turn RankedResults into the final natural-language answer.

Grounding rule: the LLM is only allowed to work from the snippets we
already extracted (positive_snippets/negative_snippets/other_pros/cons) --
it's asked to synthesize/phrase, not invent new claims. This keeps the
"praise pad thai" summaries traceable back to real review text.
"""
import json
from typing import Optional

from .llm_client import LLMClient
from .schemas import RankedResult

SYSTEM_PROMPT = """You are a dining assistant. You will be given a list of \
candidate restaurants, each with: name, star rating, distance, and evidence \
snippets extracted from real reviews (dish-specific praise/criticism, plus \
other pros/cons). Write a friendly, concise recommendation for each \
restaurant using ONLY the evidence given -- do not invent details, prices, \
or claims not present in the snippets. If a restaurant has no dish-specific \
snippets, say so plainly rather than fabricating one.

Return ONLY a JSON object: {"recommendations": [{"name": ..., "summary": ...}, ...]}"""


def generate_response(query_raw: str, dish_terms: list[str], results: list[RankedResult],
                       llm: Optional[LLMClient] = None) -> dict:
    llm = llm or LLMClient()

    payload = {
        "user_query": query_raw,
        "dish_terms": dish_terms,
        "candidates": [
            {
                "name": r.business.name,
                "stars": r.business.stars,
                "distance_km": r.distance_km,
                "dish_positive_snippets": r.aspect_summary.positive_snippets,
                "dish_negative_snippets": r.aspect_summary.negative_snippets,
                "other_pros": r.aspect_summary.other_pros,
                "other_cons": r.aspect_summary.other_cons,
                "n_dish_mentions_found": len(r.aspect_summary.dish_mentions),
            }
            for r in results
        ],
    }

    return llm.complete_json(SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False))
