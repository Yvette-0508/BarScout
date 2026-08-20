"""Heat composition, reputation gating and final ranking."""

from __future__ import annotations

from barscout.models import ReservationModel
from barscout.scoring import heat as heat_module
from barscout.scoring import rank as rank_module
from barscout.scoring import reputation as reputation_module
from barscout.scoring import scarcity as scarcity_module
from barscout.vibe import FitResult
from barscout.weights import load_weights

W = load_weights()


# --- reputation ------------------------------------------------------------


def test_bayesian_shrink_punishes_thin_samples():
    """4.9 from twelve reviews must not outrank 4.5 from three thousand: the
    first number is mostly noise, and trivially bought."""
    thin = reputation_module.bayesian_rating(4.9, 12, prior_weight=200, city_mean=4.3)
    thick = reputation_module.bayesian_rating(4.5, 3000, prior_weight=200, city_mean=4.3)
    assert thin < thick


def test_gate_rejects_low_review_count():
    result = reputation_module.evaluate(4.8, 10, weights=W)
    assert not result.passes_gate
    assert "10 reviews" in result.reason


def test_award_bypasses_review_gate():
    """A place open six weeks with thirty reviews and a serious list placement is
    exactly what a 'what's hot' tool should surface."""
    result = reputation_module.evaluate(4.6, 30, weights=W, award_ranks=[7])
    assert result.passes_gate
    assert result.reason == "award-listed"


def test_gate_can_be_relaxed_by_profile():
    lenient = load_weights("discovery")
    assert reputation_module.evaluate(4.5, 20, weights=lenient).passes_gate
    assert not reputation_module.evaluate(4.5, 20, weights=W).passes_gate


# --- heat ------------------------------------------------------------------


def test_trust_discounts_soft_signals_only():
    """The central design claim: a venue with bought reviews but genuinely
    vanishing tables should barely be penalised, because the bookings are the
    better evidence."""
    honest = heat_module.compute(
        heat_module.HeatInput(scarcity=0.9, momentum=0.9, trust=1.0, history_days=60), W
    )
    faked = heat_module.compute(
        heat_module.HeatInput(scarcity=0.9, momentum=0.9, trust=0.35, history_days=60), W
    )
    assert faked.heat < honest.heat
    # hard_share is 0.75, so at most 25% of the score is exposed to the discount
    assert faked.heat > honest.heat * 0.8


def test_hard_signals_are_untouched_by_trust():
    a = heat_module.compute(heat_module.HeatInput(scarcity=0.8, trust=1.0), W)
    b = heat_module.compute(heat_module.HeatInput(scarcity=0.8, trust=0.3), W)
    assert a.heat == b.heat


def test_soft_only_score_is_capped():
    """Bought reviews alone must never reach the top of the ranking."""
    result = heat_module.compute(
        heat_module.HeatInput(momentum=1.0, editorial=1.0, trust=1.0), W
    )
    assert result.heat <= 55.0
    assert any("capped" in n for n in result.notes)


def test_missing_signal_is_not_treated_as_zero():
    """Absent footfall data is ignorance, not emptiness."""
    with_traffic = heat_module.compute(
        heat_module.HeatInput(scarcity=0.8, traffic=0.8), W
    )
    without = heat_module.compute(heat_module.HeatInput(scarcity=0.8), W)
    assert abs(with_traffic.heat - without.heat) < 1e-6


def test_cold_start_falls_back_to_prior_and_says_so():
    result = heat_module.compute(heat_module.HeatInput(reputation_prior=0.9), W)
    assert result.heat > 0
    assert any("cold start" in n for n in result.notes)


def test_no_signals_at_all_scores_zero():
    result = heat_module.compute(heat_module.HeatInput(), W)
    assert result.heat == 0.0


def test_hard_share_is_tunable():
    data = heat_module.HeatInput(scarcity=0.2, momentum=1.0, trust=1.0)
    balanced = heat_module.compute(data, W)
    scarcity_led = heat_module.compute(data, load_weights("scarcity-first"))
    assert scarcity_led.heat < balanced.heat


# --- scarcity --------------------------------------------------------------


def test_capacity_factor_damps_tiny_venues():
    """Without this, 'hardest to book' collapses into 'smallest room'."""
    tiny = scarcity_module.capacity_factor(12)
    mid = scarcity_module.capacity_factor(60)
    big = scarcity_module.capacity_factor(220)
    assert tiny < mid < big
    assert abs(mid - 1.0) < 1e-9


def test_scarcity_none_without_history():
    result = scarcity_module.compute(scarcity_module.ScarcityInput(), W)
    assert result.score is None
    assert result.mode == "cold"
    assert "no booking history" in result.explain()


def test_scarcity_renormalises_over_available_features():
    """A venue with only fill-rate history still gets a usable score — missing
    data must not read as 'easy to book'."""
    from datetime import date

    data = scarcity_module.ScarcityInput(
        prime_open_by_date={date(2026, 8, 7): 1},
        prime_total_by_date={date(2026, 8, 7): 10},
        history_days=40,
    )
    result = scarcity_module.compute(data, W)
    assert result.score is not None and result.score > 0.5
    assert result.available == ["fill_rate"]
    assert "slot_half_life" in result.missing


def test_history_ramp_scales_confidence():
    from datetime import date

    def build(days: int):
        return scarcity_module.ScarcityInput(
            prime_open_by_date={date(2026, 8, 7): 0},
            prime_total_by_date={date(2026, 8, 7): 10},
            history_days=days,
        )

    cold = scarcity_module.compute(build(2), W).score
    warm = scarcity_module.compute(build(14), W).score
    full = scarcity_module.compute(build(60), W).score
    assert cold < warm < full


# --- ranking ---------------------------------------------------------------


def candidate(name: str, *, fit_score: float, heat: float, trust: float, **kwargs):
    return rank_module.Candidate(
        venue_id=abs(hash(name)) % 10_000,
        name=name,
        fit=FitResult(score=fit_score),
        heat=heat_module.HeatResult(heat=heat),
        trust=trust,
        availability=kwargs.pop(
            "availability",
            rank_module.AvailabilityState(
                has_slots=True, reservation_model=ReservationModel.RESERVABLE
            ),
        ),
        **kwargs,
    )


def test_geometric_composition_lets_any_axis_veto():
    """An additive score would let a scorching bar that's wrong for the occasion
    win on heat alone. These are conjunctive requirements."""
    wrong_but_hot = candidate("Hot & Wrong", fit_score=0.30, heat=99, trust=1.0)
    right_and_warm = candidate("Right & Warm", fit_score=0.95, heat=55, trust=1.0)

    a = rank_module.score_candidate(wrong_but_hot, W)
    b = rank_module.score_candidate(right_and_warm, W)
    assert b.score > a.score


def test_min_fit_gate_excludes():
    assert rank_module.score_candidate(
        candidate("Way Off", fit_score=0.05, heat=99, trust=1.0), W
    ) is None


def test_min_trust_gate_excludes():
    assert rank_module.score_candidate(
        candidate("Suspicious", fit_score=0.9, heat=90, trust=0.10), W
    ) is None


def test_zero_exponent_does_not_resurrect_a_zero_axis():
    """0 ** 0 is 1 — guard against an axis with a zeroed exponent reviving a
    candidate that scored nothing on it."""
    weights = load_weights(overrides=["compose.heat=0", "compose.min_fit=0.0"])
    result = rank_module.score_candidate(
        candidate("No Heat", fit_score=0.9, heat=0.0, trust=1.0), weights
    )
    assert result is not None
    assert result.score > 0


def test_walkin_only_gets_its_own_lane_not_deleted():
    """Filtering on availability would delete some of the best bars in any city
    — several of the very best take no reservations at all."""
    walkin = candidate(
        "Attaboy-like",
        fit_score=0.9,
        heat=88,
        trust=1.0,
        availability=rank_module.AvailabilityState(
            has_slots=False, reservation_model=ReservationModel.WALKIN_ONLY
        ),
    )
    lanes = rank_module.rank([walkin], W, require_availability=True)
    assert len(lanes["walk_in"]) == 1
    assert lanes["walk_in"][0].name == "Attaboy-like"


def test_just_opened_gets_promoted_lane():
    fresh = candidate(
        "Cancellation",
        fit_score=0.9,
        heat=90,
        trust=1.0,
        availability=rank_module.AvailabilityState(
            has_slots=True, newly_opened=True, reservation_model=ReservationModel.RESERVABLE
        ),
    )
    lanes = rank_module.rank([fresh], W)
    assert lanes["just_opened"] and not lanes["bookable"]
    assert "cancellation" in lanes["just_opened"][0].reasons[-1]


def test_unchecked_availability_is_flagged_not_reported_as_empty():
    """Reporting 'no availability' when we never looked would read as a fact."""
    unchecked = candidate(
        "Unknown",
        fit_score=0.9,
        heat=70,
        trust=1.0,
        availability=rank_module.AvailabilityState(
            has_slots=False, checked=False, reservation_model=ReservationModel.RESERVABLE
        ),
    )
    result = rank_module.score_candidate(unchecked, W)
    assert any("not checked" in w for w in result.warnings)


def test_profile_changes_ordering():
    hot_mismatch = candidate("Hot", fit_score=0.55, heat=95, trust=1.0)
    good_fit = candidate("Fits", fit_score=0.95, heat=50, trust=1.0)

    default_order = [
        v.name for v in rank_module.rank([hot_mismatch, good_fit], W)["bookable"]
    ]
    vibe_order = [
        v.name
        for v in rank_module.rank(
            [hot_mismatch, good_fit], load_weights("vibe-first")
        )["bookable"]
    ]
    scarcity_order = [
        v.name
        for v in rank_module.rank(
            [hot_mismatch, good_fit], load_weights("scarcity-first")
        )["bookable"]
    ]
    assert vibe_order[0] == "Fits"
    assert scarcity_order[0] == "Hot"
    assert default_order  # both present under the balanced profile
