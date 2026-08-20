"""Astroturf detection.

The most important tests here are the false-positive ones. Any classifier can
flag suspicious things; the hard requirement is not condemning an honest new bar
that happens to look identical to a fraudulent one on every individual signal.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from barscout.trust import (
    ReviewRecord,
    TrustInput,
    assess,
    newness_damping,
    rating_hollowness,
    review_burst,
    text_homogeneity,
    throwaway_author_ratio,
    traffic_divergence,
)
from barscout.weights import load_weights

BASE = datetime(2026, 3, 1, tzinfo=timezone.utc)


def organic_reviews(n: int = 120, *, spread_days: int = 300) -> list[ReviewRecord]:
    """A plausible honest history: steady arrivals, mixed ratings, varied text."""
    reviews = []
    ratings = [5, 4, 5, 4, 3, 5, 4, 5, 2, 4]
    snippets = [
        "The negroni here is excellent and the bartender talked us through the menu.",
        "Waited about forty minutes on a Saturday but the room is lovely once seated.",
        "Overpriced for what it is, though the sherry list is genuinely interesting.",
        "Came for a birthday, they found space for six of us at the back.",
        "Dark, quiet, good for a long conversation. Snacks are limited.",
        "Music was a bit loud for me but the drinks were beautifully made.",
    ]
    for i in range(n):
        reviews.append(
            ReviewRecord(
                published_at=BASE + timedelta(days=(i * spread_days) // n, hours=i % 12),
                rating=ratings[i % len(ratings)],
                text=snippets[i % len(snippets)] + f" Visit {i}.",
                author_review_count=3 + (i % 40),
            )
        )
    return reviews


def bought_reviews(n: int = 120) -> list[ReviewRecord]:
    """Purchased history: a thin real baseline, then batched arrivals of all
    fives in templated text from fresh accounts.

    The baseline matters — the burst test needs a span to measure against, and a
    venue that buys reviews generally has some genuine ones first.
    """
    reviews = []
    baseline = n // 4
    for i in range(baseline):
        reviews.append(
            ReviewRecord(
                published_at=BASE + timedelta(days=(i * 200) // max(baseline, 1)),
                rating=5,
                text="Amazing place great vibes best cocktails in the city highly recommend!",
                author_review_count=1,
            )
        )
    for i in range(n - baseline):
        day = 210 if i < (n - baseline) * 0.6 else 211  # two big batches
        reviews.append(
            ReviewRecord(
                published_at=BASE + timedelta(days=day, minutes=i * 3),
                rating=5,
                text="Amazing place great vibes best cocktails in the city highly recommend!",
                author_review_count=1,
            )
        )
    return reviews


# --- individual features ---------------------------------------------------


def test_review_burst_fires_on_batches():
    assert (review_burst(bought_reviews()) or 0) > 0.7


def test_review_burst_quiet_on_organic():
    score = review_burst(organic_reviews())
    assert score is not None and score < 0.5


def test_review_burst_needs_evidence():
    assert review_burst(organic_reviews(n=5)) is None


def test_rating_hollowness_detects_missing_middle():
    # Compared explicitly against None rather than with `or` — these features
    # legitimately return 0.0, and `0.0 or 1` would quietly invert the test.
    faked = rating_hollowness(bought_reviews())
    organic = rating_hollowness(organic_reviews())
    assert faked is not None and faked > 0.8
    assert organic is not None and organic < 0.5


def test_throwaway_authors():
    faked = throwaway_author_ratio(bought_reviews())
    organic = throwaway_author_ratio(organic_reviews())
    assert faked is not None and faked > 0.9
    assert organic is not None and organic < 0.2


def test_text_homogeneity_catches_templates():
    faked = text_homogeneity(bought_reviews())
    organic = text_homogeneity(organic_reviews())
    assert faked is not None and faked > 0.8
    assert organic is not None and organic < 0.6


def test_traffic_divergence_is_one_directional():
    """Reviews outpacing footfall is suspicious; footfall outpacing reviews is
    just a bar whose customers don't write reviews — which is most bars."""
    assert (traffic_divergence(4.0, 0.0) or 0) > 0.8
    assert traffic_divergence(0.0, 4.0) == 0.0
    assert traffic_divergence(None, 1.0) is None


# --- composition -----------------------------------------------------------


def test_bought_history_is_discounted():
    result = assess(
        TrustInput(
            reviews=bought_reviews(),
            venue_first_seen=date(2023, 1, 1),
            review_velocity_z=5.0,
            traffic_z=0.0,
            as_of=date(2026, 8, 1),
        )
    )
    assert result.trust < 0.6
    assert result.flags


def test_organic_history_is_not_penalised():
    result = assess(
        TrustInput(
            reviews=organic_reviews(),
            venue_first_seen=date(2019, 1, 1),
            review_velocity_z=0.8,
            traffic_z=1.1,
            as_of=date(2026, 8, 1),
        )
    )
    assert result.trust > 0.85
    assert not result.flags


def test_no_evidence_means_full_trust_not_suspicion():
    """Silence is not guilt. A venue we know nothing about must not be
    penalised for our own ignorance."""
    result = assess(TrustInput())
    assert result.trust == 1.0
    assert "insufficient evidence" in result.notes


def test_new_venue_is_damped():
    """The false positive that matters most: a legitimately excellent bar open
    six weeks looks like every fraud pattern at once. If this test fails, the
    tool systematically buries exactly the openings it exists to surface."""
    reviews = bought_reviews()  # burst + fives + fresh accounts + templates
    new = assess(
        TrustInput(
            reviews=reviews,
            venue_first_seen=date(2026, 7, 10),
            as_of=date(2026, 8, 1),
        )
    )
    established = assess(
        TrustInput(
            reviews=reviews,
            venue_first_seen=date(2021, 1, 1),
            as_of=date(2026, 8, 1),
        )
    )
    assert new.trust > established.trust


def test_damping_curve_is_monotonic():
    ages = [10, 45, 120, 200, 270, 500]
    values = [newness_damping(a) for a in ages]
    assert values == sorted(values)
    assert values[0] < 0.3
    assert values[-1] == 1.0


def test_trust_never_hits_zero():
    """Never zero out a venue on inference alone."""
    result = assess(
        TrustInput(
            reviews=bought_reviews(),
            venue_first_seen=date(2015, 1, 1),
            review_velocity_z=9.0,
            traffic_z=-2.0,
            editorial_count_90d=10,
            professional_photo_ratio=1.0,
            scarcity=0.0,
            as_of=date(2026, 8, 1),
        )
    )
    assert result.trust > 0.0


def test_weights_override_changes_floor():
    data = TrustInput(
        reviews=bought_reviews(),
        venue_first_seen=date(2015, 1, 1),
        review_velocity_z=9.0,
        traffic_z=-2.0,
        as_of=date(2026, 8, 1),
    )
    lenient = assess(data, load_weights("default"))
    strict = assess(data, load_weights("trust-strict"))
    assert strict.trust < lenient.trust


def test_disabling_newness_damping_via_weights():
    data = TrustInput(
        reviews=bought_reviews(),
        venue_first_seen=date(2026, 7, 10),
        as_of=date(2026, 8, 1),
    )
    damped = assess(data, load_weights("default"))
    undamped = assess(data, load_weights("trust-strict"))  # damping off
    assert undamped.trust < damped.trust
