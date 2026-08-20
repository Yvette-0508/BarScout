"""Astroturf detection — deciding how much of the apparent hype is real.

The organising principle for this whole module is **cost to fake**. Popularity
signals are not equally trustworthy, and they differ by orders of magnitude in
what it costs to manufacture one:

===========================  ==========================================
Signal                       What faking it costs
===========================  ==========================================
Availability decay           Real bookings, real deposits, real no-shows.
                             Prohibitive at scale, and self-defeating —
                             blocking your own tables loses money.
Foot traffic                 Actual bodies in the room.
Review count velocity        A few hundred dollars.
Star rating                  A few hundred dollars.
Editorial coverage           A PR retainer.
===========================  ==========================================

Two consequences run through the design. First, the ranking should lean on the
expensive signals by default — that is passive fraud resistance, and it is worth
more than any classifier. Second, the cheap signals still carry real
information, so rather than discarding them we discount them by an explicit
trust estimate, computed here.

Trust is therefore **not** another popularity axis to average in. It is a
multiplier applied only to the fakeable component of heat (see
``scoring.heat``). A bar with bought reviews but tables that genuinely vanish in
four minutes is still hot; a bar with 900 five-star reviews whose Friday 8pm
slot sits open all week is not.

**The false-positive that matters.** Every signal here also fires for a
legitimately excellent brand-new bar: reviews arrive in a burst, the reviewers
are first-timers, coverage is heavy, and there is no booking history yet. That
is what "just opened and people love it" looks like. Age-aware damping is not a
refinement, it is the difference between this module working and it
systematically burying every new opening — which is exactly the category a
"what's hot" tool exists to surface.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid a circular import at runtime
    from .weights import Weights

# Below this, distributional tests are noise. Report "unknown", not "suspicious":
# absence of evidence is not evidence of fraud, and a quiet neighbourhood bar
# with 30 honest reviews must not be punished for being quiet.
MIN_REVIEWS_FOR_DISTRIBUTION = 25
MIN_REVIEWS_FOR_TEXT = 12

# Empirical shape of an honest rating distribution for a well-liked bar. Real
# distributions are J-shaped but *continuous*; bought ones are bimodal with a
# hollow middle, because nobody pays for a considered four-star review.
CITY_NORM_HOLLOWNESS = 0.62

TRUST_FLOOR = 0.35  # Never zero out a venue on inference alone.


@dataclass(slots=True)
class ReviewRecord:
    """The subset of a review this module needs."""

    published_at: datetime | None
    rating: float | None
    text: str = ""
    author_review_count: int | None = None
    author_is_local_guide: bool | None = None


@dataclass(slots=True)
class TrustInput:
    """Everything the assessment reads. Assembled by the pipeline so this module
    stays pure and testable."""

    reviews: list[ReviewRecord] = field(default_factory=list)
    venue_first_seen: date | None = None
    opened_on: date | None = None

    # Cross-modal comparisons. These are what make the assessment hard to beat:
    # to defeat them you must fake the expensive signals too.
    review_velocity_z: float | None = None
    traffic_z: float | None = None
    scarcity: float | None = None

    editorial_count_90d: int = 0
    professional_photo_ratio: float | None = None
    as_of: date | None = None


@dataclass(slots=True)
class TrustResult:
    trust: float
    flags: list[str] = field(default_factory=list)
    features: dict[str, float] = field(default_factory=dict)
    notes: str = ""

    def explain(self) -> str:
        if not self.flags:
            return "no manipulation signals"
        return "; ".join(self.flags)


# ---------------------------------------------------------------------------
# Individual features. Each returns 0..1 where 1 = maximally suspicious, or
# None when there is not enough evidence to judge.
# ---------------------------------------------------------------------------


def review_burst(reviews: list[ReviewRecord], *, as_of: date | None = None) -> float | None:
    """Robust z-score of the busiest review day against the venue's own baseline.

    Bought reviews arrive in batches because they are bought in batches. Uses
    median/MAD rather than mean/stdev, since a single large spike inflates a
    standard deviation enough to hide itself.
    """
    dated = [r.published_at.date() for r in reviews if r.published_at]
    if len(dated) < MIN_REVIEWS_FOR_DISTRIBUTION:
        return None

    as_of = as_of or max(dated)
    start = min(dated)
    span_days = max(1, (as_of - start).days)
    if span_days < 14:
        return None

    counts = Counter(dated)
    daily = [counts.get(start + timedelta(days=i), 0) for i in range(span_days + 1)]

    median = statistics.median(daily)
    mad = statistics.median([abs(d - median) for d in daily]) or 0.5
    peak = max(daily)
    z = (peak - median) / (1.4826 * mad)

    # z of 6 is unremarkable for a venue that went viral once; 15+ is a batch.
    return _squash(z, midpoint=12.0, steepness=0.35)


def rating_hollowness(reviews: list[ReviewRecord]) -> float | None:
    """Detect the missing middle in the star distribution.

    Honest opinion is continuous: people who liked a bar a lot leave fours as
    well as fives. Purchased opinion is not — it is all fives, sometimes with a
    cluster of ones from a competitor doing the same thing in reverse.
    """
    buckets = Counter(
        int(round(r.rating)) for r in reviews if r.rating and 1 <= r.rating <= 5
    )
    total = sum(buckets.values())
    if total < MIN_REVIEWS_FOR_DISTRIBUTION:
        return None

    extremes = buckets.get(5, 0) + buckets.get(1, 0)
    middle = buckets.get(2, 0) + buckets.get(3, 0) + buckets.get(4, 0)
    hollowness = extremes / total

    if middle == 0 and total >= MIN_REVIEWS_FOR_DISTRIBUTION:
        return 0.95

    excess = hollowness - CITY_NORM_HOLLOWNESS
    return _squash(excess, midpoint=0.20, steepness=12.0) if excess > 0 else 0.0


def throwaway_author_ratio(reviews: list[ReviewRecord]) -> float | None:
    """Share of reviews from accounts with essentially no history.

    The cheapest reviews come from accounts that exist to leave them.
    """
    known = [r for r in reviews if r.author_review_count is not None]
    if len(known) < MIN_REVIEWS_FOR_DISTRIBUTION:
        return None
    throwaway = sum(1 for r in known if (r.author_review_count or 0) <= 1)
    ratio = throwaway / len(known)
    # A third first-timers is normal for a popular bar; three quarters is not.
    return _squash(ratio, midpoint=0.55, steepness=9.0)


def text_homogeneity(reviews: list[ReviewRecord], *, max_pairs: int = 400) -> float | None:
    """Mean pairwise similarity of review text.

    Reviews written to order cluster in vocabulary and length even when
    superficially reworded. Character 4-grams catch light paraphrase that
    word-level comparison misses.
    """
    texts = [r.text.strip().lower() for r in reviews if r.text and len(r.text.strip()) >= 20]
    if len(texts) < MIN_REVIEWS_FOR_TEXT:
        return None

    grams = [_char_ngrams(t, 4) for t in texts]
    grams = [g for g in grams if g]
    if len(grams) < MIN_REVIEWS_FOR_TEXT:
        return None

    similarities: list[float] = []
    step = max(1, (len(grams) * (len(grams) - 1) // 2) // max_pairs)
    counter = 0
    for i in range(len(grams)):
        for j in range(i + 1, len(grams)):
            counter += 1
            if counter % step:
                continue
            similarities.append(_jaccard(grams[i], grams[j]))

    if not similarities:
        return None
    mean_similarity = sum(similarities) / len(similarities)
    # Honest reviews of the same bar share vocabulary — 0.15-0.25 is normal.
    return _squash(mean_similarity, midpoint=0.42, steepness=14.0)


def traffic_divergence(review_velocity_z: float | None, traffic_z: float | None) -> float | None:
    """Reviews surging while the room is not.

    The strongest test available, because it pits a cheap signal against an
    expensive one. Buying reviews is easy; filling a room to match them is not.
    Only fires in one direction — traffic exceeding reviews is just a bar whose
    customers do not write reviews, which is most bars.
    """
    if review_velocity_z is None or traffic_z is None:
        return None
    gap = review_velocity_z - traffic_z
    return _squash(gap, midpoint=2.0, steepness=1.0) if gap > 0 else 0.0


def press_without_demand(
    editorial_count_90d: int, scarcity: float | None, traffic_z: float | None
) -> float | None:
    """Heavy coverage that has not translated into pressure on the door.

    This is the signature of a PR push rather than a hit. Note it is not
    necessarily dishonest — the coverage may be sincere — but it means the hype
    is not yet evidence of demand, which is what we are trying to measure.
    """
    if editorial_count_90d < 3:
        return None
    demand_signals = [s for s in (scarcity, _z_to_unit(traffic_z)) if s is not None]
    if not demand_signals:
        return None
    demand = max(demand_signals)
    press = min(1.0, editorial_count_90d / 8.0)
    gap = press - demand
    return _squash(gap, midpoint=0.35, steepness=6.0) if gap > 0 else 0.0


def photo_staging(professional_photo_ratio: float | None) -> float | None:
    """A photo set with no customer snapshots in it.

    Somewhere people actually go accumulates bad photos of good drinks. An
    all-professional gallery means the images come from a marketing folder, not
    from the room.
    """
    if professional_photo_ratio is None:
        return None
    return _squash(professional_photo_ratio, midpoint=0.85, steepness=12.0)


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------

# Fallback weights, used only when no weights file is supplied. The live values
# come from `config/weights.yaml` under `trust.features` and are meant to be
# hand-tuned — see `barscout weights show`. They reflect how hard each signal is
# to fool, not how often it fires: cross-modal checks dominate because defeating
# them means paying the expensive costs too.
FEATURE_WEIGHTS: dict[str, float] = {
    "traffic_divergence": 0.26,
    "review_burst": 0.20,
    "throwaway_authors": 0.16,
    "rating_hollowness": 0.14,
    "text_homogeneity": 0.12,
    "press_without_demand": 0.07,
    "photo_staging": 0.05,
}

FLAG_LABELS: dict[str, str] = {
    "traffic_divergence": "reviews rising faster than actual footfall",
    "review_burst": "reviews arrived in batches",
    "throwaway_authors": "most reviewers have no other reviews",
    "rating_hollowness": "all 5s and 1s, no middle",
    "text_homogeneity": "reviews read like the same template",
    "press_without_demand": "heavy press, no pressure on the door",
    "photo_staging": "only professional photos, no customer snapshots",
}


def venue_age_days(data: TrustInput) -> int | None:
    reference = data.opened_on or data.venue_first_seen
    if reference is None:
        return None
    as_of = data.as_of or date.today()
    return max(0, (as_of - reference).days)


def newness_damping(age_days: int | None) -> float:
    """How much to trust the suspicion signals, given how new the venue is.

    A bar open three weeks legitimately looks like every fraud pattern at once:
    a burst of reviews from people reviewing for the first time, a wave of press,
    and no booking history to corroborate any of it. Suppressing that damping
    would make the tool reliably worst at the thing it is for — finding the place
    that just got hot.

    Returns a multiplier in [0.25, 1.0], reaching full strength at ~9 months.
    """
    if age_days is None:
        return 0.6  # unknown age: partial credit, neither trusted nor condemned
    if age_days < 45:
        return 0.25
    if age_days > 270:
        return 1.0
    return 0.25 + 0.75 * ((age_days - 45) / (270 - 45))


def assess(data: TrustInput, weights: "Weights | None" = None) -> TrustResult:
    """Compute a trust multiplier in ``[floor, 1.0]``.

    Only features with enough evidence contribute, and the weights of the ones
    that do are renormalised — so a venue we know little about lands near 1.0
    (no discount) rather than being penalised for our own ignorance. Silence is
    not guilt.

    ``weights`` supplies ``trust.features``, ``trust.floor`` and
    ``trust.newness_damping``; omit it and the module falls back to the
    constants above.
    """
    feature_weights = FEATURE_WEIGHTS
    floor = TRUST_FLOOR
    damping_enabled = True
    if weights is not None:
        feature_weights = weights.normalized("trust.features", FEATURE_WEIGHTS)
        floor = weights.f("trust.floor", TRUST_FLOOR)
        damping_enabled = weights.b("trust.newness_damping", True)

    raw: dict[str, float | None] = {
        "review_burst": review_burst(data.reviews, as_of=data.as_of),
        "rating_hollowness": rating_hollowness(data.reviews),
        "throwaway_authors": throwaway_author_ratio(data.reviews),
        "text_homogeneity": text_homogeneity(data.reviews),
        "traffic_divergence": traffic_divergence(data.review_velocity_z, data.traffic_z),
        "press_without_demand": press_without_demand(
            data.editorial_count_90d, data.scarcity, data.traffic_z
        ),
        "photo_staging": photo_staging(data.professional_photo_ratio),
    }

    present = {k: v for k, v in raw.items() if v is not None}
    features = {k: round(v, 4) for k, v in present.items()}

    if not present:
        return TrustResult(
            trust=1.0,
            flags=[],
            features={},
            notes="insufficient evidence to assess authenticity",
        )

    total_weight = sum(feature_weights.get(k, 0.0) for k in present) or 1e-9
    suspicion = (
        sum(feature_weights.get(k, 0.0) * v for k, v in present.items()) / total_weight
    )

    age = venue_age_days(data)
    damping = newness_damping(age) if damping_enabled else 1.0
    suspicion *= damping

    # Coverage discount: an assessment resting on two of seven features should
    # not swing the ranking as hard as one resting on all seven.
    coverage = total_weight / (sum(feature_weights.values()) or 1.0)
    suspicion *= 0.5 + 0.5 * min(1.0, coverage)

    trust = 1.0 - (1.0 - floor) * min(1.0, suspicion)

    flags = [FLAG_LABELS[k] for k, v in sorted(present.items(), key=lambda kv: -kv[1]) if v >= 0.5]

    notes = f"{len(present)}/{len(raw)} signals available"
    if age is not None and damping < 1.0:
        notes += f"; damped {damping:.2f}x — venue is {age}d old"

    features["_damping"] = round(damping, 3)
    features["_coverage"] = round(coverage, 3)
    features["_suspicion"] = round(suspicion, 4)

    return TrustResult(trust=round(trust, 4), flags=flags, features=features, notes=notes)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _squash(value: float, *, midpoint: float, steepness: float) -> float:
    """Logistic mapping to 0..1, hitting 0.5 at ``midpoint``."""
    return 1.0 / (1.0 + math.exp(-steepness * (value - midpoint)))


def _z_to_unit(z: float | None) -> float | None:
    if z is None:
        return None
    return _squash(z, midpoint=1.0, steepness=1.2)


def _char_ngrams(text: str, n: int) -> set[str]:
    squeezed = " ".join(text.split())
    if len(squeezed) < n:
        return set()
    return {squeezed[i : i + n] for i in range(len(squeezed) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
