"""Style matching. The tests below encode the design decisions, not just the code."""

from __future__ import annotations

from barscout.vibe import VibeVector, aggregate_axis, fit


def q(**axes) -> VibeVector:
    vector = VibeVector()
    for key, value in axes.items():
        vector.with_axis(key, value)
    return vector


def test_unconstrained_query_fits_everything():
    assert fit(VibeVector(), q(energy=0.9)).score == 1.0


def test_unmentioned_axes_are_ignored():
    """The core rule: asking for quiet must not penalise a bright room.

    Scoring axes the user never mentioned is the most common way a vibe matcher
    returns things that are mathematically similar and practically wrong.
    """
    query = q(energy=0.1)
    dark = q(energy=0.1, brightness=0.05)
    bright = q(energy=0.1, brightness=0.95)
    assert fit(query, dark).score == fit(query, bright).score


def test_close_match_scores_higher_than_opposite():
    query = q(energy=0.1, intimacy=0.9)
    good = q(energy=0.15, intimacy=0.85)
    bad = q(energy=0.95, intimacy=0.1)
    assert fit(query, good).score > 0.8
    assert fit(query, bad).score < 0.2


def test_unknown_axis_is_a_mild_discount_not_exclusion():
    """A venue we know nothing about should rank below a known match but must
    still be reachable — excluding unmeasured venues biases results toward
    well-documented tourist bars."""
    query = q(energy=0.1)
    known_good = q(energy=0.1)
    unknown = VibeVector()

    known_score = fit(query, known_good).score
    unknown_score = fit(query, unknown).score
    assert known_score > unknown_score > 0.5
    assert "energy (unknown)" in fit(query, unknown).ignored


def test_emphasis_weights_axes():
    """An emphatic constraint should dominate a passing one."""
    query = VibeVector()
    query.with_axis("energy", 0.1, confidence=1.0)     # "dead quiet"
    query.with_axis("craft", 0.9, confidence=0.3)      # "good drinks would be nice"

    quiet_simple = q(energy=0.1, craft=0.1)
    loud_crafty = q(energy=0.9, craft=0.9)
    assert fit(query, quiet_simple).score > fit(query, loud_crafty).score


def test_tag_hits_and_misses_are_reported():
    query = VibeVector()
    query.tags = {"rooftop", "cocktails"}
    venue = VibeVector()
    venue.tags = {"cocktails", "basement"}

    result = fit(query, venue)
    assert result.tag_hits == ["cocktails"]
    assert result.tag_misses == ["rooftop"]
    assert 0 < result.score < 1


def test_venue_confidence_damps_influence():
    """A confident venue reading should move the score more than a shaky one."""
    query = q(energy=0.9)
    confident = VibeVector()
    confident.with_axis("energy", 0.1, confidence=1.0)
    shaky = VibeVector()
    shaky.with_axis("energy", 0.1, confidence=0.05)
    assert fit(query, shaky).score > fit(query, confident).score


def test_aggregate_axis_penalises_disagreement():
    """Reviews split between 'unbearably loud' and 'lovely and quiet' must
    produce a mid value we do not trust — not a confident mid value."""
    agree_value, agree_conf = aggregate_axis([(0.8, 1.0), (0.82, 1.0), (0.78, 1.0)])
    split_value, split_conf = aggregate_axis([(0.05, 1.0), (0.95, 1.0), (0.1, 1.0)])

    assert agree_value is not None and split_value is not None
    assert agree_conf > split_conf


def test_aggregate_axis_saturates_with_volume():
    _, few = aggregate_axis([(0.5, 1.0)])
    _, many = aggregate_axis([(0.5, 1.0)] * 20)
    assert many > few
    assert many <= 1.0


def test_aggregate_axis_handles_no_evidence():
    assert aggregate_axis([]) == (None, 0.0)
    assert aggregate_axis([(0.5, 0.0)]) == (None, 0.0)
