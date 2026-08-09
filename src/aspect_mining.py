"""
Stage 3 -- the core differentiator of this project.

Goal: given a business's reviews and a target dish (e.g. "pad thai"), find
the specific sentences that talk about that dish, classify their sentiment,
and separately surface other salient pros/cons (service, wait time, value)
that reviewers mention -- all grounded in real review text, not hallucinated.

Two interchangeable backends (config.ASPECT_MINING_MODE):

"hybrid" (default): sentence-embedding cosine similarity to the dish term
    + a lexicon sentiment scorer (VADER). Cheap, fast, no LLM calls --
    good for scanning many reviews per business.

"llm": few-shot LLM extraction per review. More accurate at handling
    negation/sarcasm/implicit mentions, costs tokens. Useful as the
    "accuracy ceiling" to compare the cheap path against in the eval
    harness.

Both backends produce the same AspectSummary shape so ranking/response
generation downstream don't care which one ran.
"""
import re
from functools import lru_cache
from typing import Optional

from . import config
from .llm_client import LLMClient
from .schemas import AspectSummary, DishMention

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


@lru_cache(maxsize=1)
def _get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBEDDING_MODEL_NAME)


@lru_cache(maxsize=1)
def _get_vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    return SentimentIntensityAnalyzer()


def _sentiment_label(compound: float) -> str:
    if compound >= 0.25:
        return "positive"
    if compound <= -0.25:
        return "negative"
    return "neutral"


# ---------------------------------------------------------------------
# Hybrid backend
# ---------------------------------------------------------------------
def _mine_hybrid(business_id: str, reviews: list[dict], dish_terms: list[str]) -> AspectSummary:
    embedder = _get_embedder()
    vader = _get_vader()

    dish_query = " ".join(dish_terms) if dish_terms else ""
    dish_vec = embedder.encode([dish_query])[0] if dish_query else None

    mentions: list[DishMention] = []
    all_sentences: list[tuple[str, str]] = []  # (review_id, sentence) for "other pros/cons"

    for r in reviews:
        sentences = _split_sentences(r.get("text", ""))
        for s in sentences:
            all_sentences.append((r["review_id"], s))

        if dish_vec is None or not sentences:
            continue

        sent_vecs = embedder.encode(sentences)
        sims = sent_vecs @ dish_vec / (
            (sent_vecs ** 2).sum(axis=1) ** 0.5 * (dish_vec ** 2).sum() ** 0.5 + 1e-8
        )
        for sentence, sim in zip(sentences, sims):
            if sim >= config.DISH_SIMILARITY_THRESHOLD:
                vs = vader.polarity_scores(sentence)
                mentions.append(DishMention(
                    review_id=r["review_id"],
                    business_id=business_id,
                    snippet=sentence,
                    sentiment=_sentiment_label(vs["compound"]),
                    sentiment_score=vs["compound"],
                    similarity=float(sim),
                ))

    positive = [m.snippet for m in mentions if m.sentiment == "positive"][:3]
    negative = [m.snippet for m in mentions if m.sentiment == "negative"][:3]

    dish_sentiment_score = (
        sum(m.sentiment_score for m in mentions) / len(mentions) if mentions else 0.0
    )

    # "other pros/cons": highest-|sentiment| general sentences that are NOT
    # dish mentions -- cheap proxy for salient non-dish opinions.
    dish_snippets = {m.snippet for m in mentions}
    other_scored = []
    for review_id, sentence in all_sentences:
        if sentence in dish_snippets:
            continue
        vs = vader.polarity_scores(sentence)
        other_scored.append((sentence, vs["compound"]))

    other_scored.sort(key=lambda x: x[1])
    other_cons = [s for s, score in other_scored if score <= -0.25][:2]
    other_scored.sort(key=lambda x: -x[1])
    other_pros = [s for s, score in other_scored if score >= 0.25][:2]

    return AspectSummary(
        business_id=business_id,
        dish_mentions=mentions,
        dish_sentiment_score=dish_sentiment_score,
        positive_snippets=positive,
        negative_snippets=negative,
        other_pros=other_pros,
        other_cons=other_cons,
    )


# ---------------------------------------------------------------------
# LLM backend
# ---------------------------------------------------------------------
_LLM_SYSTEM_PROMPT = """You perform dish-level aspect extraction on a single restaurant review. \
Given a target dish and a review, return ONLY a JSON object with keys:
- mentions_dish: bool
- sentiment: "positive" | "negative" | "neutral" | null   (sentiment toward the dish specifically, null if not mentioned)
- snippet: string | null   (the exact sentence/span from the review that discusses the dish, null if not mentioned)
- other_pro: string | null (one short non-dish positive point, e.g. about service/ambience/value, or null)
- other_con: string | null (one short non-dish negative point, or null)

Only use text that literally appears in the review. Do not invent snippets."""


def _mine_llm(business_id: str, reviews: list[dict], dish_terms: list[str],
              llm: Optional[LLMClient] = None) -> AspectSummary:
    llm = llm or LLMClient()
    dish_query = ", ".join(dish_terms) if dish_terms else "the food in general"

    mentions: list[DishMention] = []
    other_pros, other_cons = [], []

    for r in reviews:
        user_prompt = f"Target dish: {dish_query}\n\nReview:\n{r.get('text', '')}"
        try:
            result = llm.complete_json(_LLM_SYSTEM_PROMPT, user_prompt)
        except Exception:
            continue

        if result.get("mentions_dish") and result.get("snippet"):
            score_map = {"positive": 0.6, "negative": -0.6, "neutral": 0.0}
            sentiment = result.get("sentiment") or "neutral"
            mentions.append(DishMention(
                review_id=r["review_id"],
                business_id=business_id,
                snippet=result["snippet"],
                sentiment=sentiment,
                sentiment_score=score_map.get(sentiment, 0.0),
                similarity=1.0,  # not applicable in LLM mode
            ))
        if result.get("other_pro"):
            other_pros.append(result["other_pro"])
        if result.get("other_con"):
            other_cons.append(result["other_con"])

    positive = [m.snippet for m in mentions if m.sentiment == "positive"][:3]
    negative = [m.snippet for m in mentions if m.sentiment == "negative"][:3]
    dish_sentiment_score = (
        sum(m.sentiment_score for m in mentions) / len(mentions) if mentions else 0.0
    )

    return AspectSummary(
        business_id=business_id,
        dish_mentions=mentions,
        dish_sentiment_score=dish_sentiment_score,
        positive_snippets=positive,
        negative_snippets=negative,
        other_pros=other_pros[:2],
        other_cons=other_cons[:2],
    )


# ---------------------------------------------------------------------
def mine_aspects(business_id: str, reviews: list[dict], dish_terms: list[str],
                  mode: Optional[str] = None, llm: Optional[LLMClient] = None) -> AspectSummary:
    mode = mode or config.ASPECT_MINING_MODE
    if mode == "llm":
        return _mine_llm(business_id, reviews, dish_terms, llm=llm)
    return _mine_hybrid(business_id, reviews, dish_terms)
