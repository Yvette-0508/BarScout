"""Reputation: a quality gate, not a ranking signal.

Ratings are used to answer "is this place any good" and nothing else. They are
deliberately kept out of the ordering, because a star average is stale by
construction — it aggregates years of opinion, so it cannot distinguish a bar
that was great in 2023 from one that is great now, which is the entire question.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..weights import Weights


@dataclass(slots=True)
class ReputationResult:
    score: float           # Bayesian-shrunk rating, on the original 0-5 scale
    raw_rating: float | None
    review_count: int
    passes_gate: bool
    reason: str = ""


def bayesian_rating(
    rating: float | None,
    review_count: int | None,
    *,
    prior_weight: float,
    city_mean: float,
) -> float:
    """Shrink a rating toward the city mean in proportion to how thin it is.

    Without this, a bar with 4.9 from twelve reviews outranks one with 4.5 from
    three thousand, which is backwards: the first number is mostly noise (and
    trivially bought), the second is a measurement.
    """
    if rating is None or not review_count:
        return city_mean
    weight = review_count / (review_count + prior_weight)
    return weight * rating + (1 - weight) * city_mean


def evaluate(
    rating: float | None,
    review_count: int | None,
    *,
    weights: Weights,
    award_ranks: list[int] | None = None,
) -> ReputationResult:
    """Apply the gate. Award-listed venues may bypass the review threshold.

    That bypass exists for a specific failure: a place open six weeks with
    thirty reviews and a spot on a serious list is exactly what a "what's hot"
    tool should surface, and a flat review-count minimum is precisely what would
    hide it.
    """
    prior_weight = weights.f("reputation.prior_weight", 200.0)
    city_mean = weights.f("reputation.city_mean", 4.3)
    min_rating = weights.f("reputation.min_rating", 4.0)
    min_reviews = weights.i("reputation.min_reviews", 50)
    award_bypass = weights.b("reputation.award_bypasses_gate", True)

    count = review_count or 0
    score = bayesian_rating(
        rating, count, prior_weight=prior_weight, city_mean=city_mean
    )
    has_award = bool(award_ranks)

    if has_award and award_bypass:
        return ReputationResult(score, rating, count, True, "award-listed")

    if count < min_reviews:
        return ReputationResult(
            score, rating, count, False, f"only {count} reviews (need {min_reviews})"
        )
    if score < min_rating:
        return ReputationResult(
            score, rating, count, False, f"adjusted rating {score:.2f} < {min_rating}"
        )
    return ReputationResult(score, rating, count, True, "")
