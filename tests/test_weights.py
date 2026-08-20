"""Weight loading, profile merging and CLI-style overrides."""

from __future__ import annotations

import pytest
import yaml

from barscout.weights import WeightError, list_profiles, load_weights


def test_default_profile_loads():
    weights = load_weights()
    assert weights.f("compose.fit", 0) > 0
    assert weights.f("heat.hard_share", 0) > 0


def test_profiles_are_diffs_over_default():
    """A profile states only what it changes and inherits everything else — so
    adding a key to `default` reaches every profile automatically."""
    default = load_weights("default")
    vibe = load_weights("vibe-first")

    assert vibe.f("compose.fit", 0) != default.f("compose.fit", 0)
    # Untouched by vibe-first, so inherited:
    assert vibe.f("reputation.city_mean", 0) == default.f("reputation.city_mean", 0)
    assert vibe.f("trust.floor", 0) == default.f("trust.floor", 0)


def test_nested_merge_preserves_siblings():
    """scarcity-first overrides heat.hard.* but not heat.hard_share's siblings."""
    profile = load_weights("scarcity-first")
    assert profile.f("heat.hard.scarcity", 0) == 0.80
    assert profile.f("heat.hard.traffic", 0) == 0.20
    # cold_start is untouched by that profile
    assert profile.i("cold_start.full_after_days", 0) == 28


def test_all_profiles_load():
    for name in list_profiles():
        weights = load_weights(name)
        assert weights.profile == name
        assert weights.f("compose.heat", -1) >= 0


def test_unknown_profile_raises():
    with pytest.raises(WeightError, match="Unknown profile"):
        load_weights("does-not-exist")


def test_override_scalar():
    weights = load_weights(overrides=["compose.trust=1.9"])
    assert weights.f("compose.trust", 0) == 1.9
    assert "compose.trust=1.9" in weights.overrides


def test_override_creates_missing_path():
    weights = load_weights(overrides=["experimental.new_knob=0.5"])
    assert weights.f("experimental.new_knob", 0) == 0.5


def test_override_type_coercion():
    weights = load_weights(
        overrides=[
            "trust.newness_damping=false",
            "reputation.min_reviews=12",
            "compose.fit=1.25",
        ]
    )
    assert weights.b("trust.newness_damping", True) is False
    assert weights.i("reputation.min_reviews", 0) == 12
    assert weights.f("compose.fit", 0) == 1.25


def test_malformed_override_raises():
    with pytest.raises(WeightError, match="path.to.key=value"):
        load_weights(overrides=["compose.trust"])


def test_normalized_rescales_without_requiring_hand_math():
    """Hand-edited weights shouldn't have to sum to 1 — that's the common case
    when someone bumps one number to see what happens."""
    weights = load_weights(overrides=["heat.hard.scarcity=8", "heat.hard.traffic=2"])
    normalized = weights.normalized("heat.hard")
    assert abs(sum(normalized.values()) - 1.0) < 1e-9
    assert abs(normalized["scarcity"] - 0.8) < 1e-9


def test_normalized_falls_back_when_section_missing():
    weights = load_weights()
    fallback = {"a": 1.0, "b": 3.0}
    normalized = weights.normalized("nope.not.here", fallback)
    assert abs(normalized["b"] - 0.75) < 1e-9


def test_normalized_handles_all_zero():
    weights = load_weights(overrides=["heat.hard.scarcity=0", "heat.hard.traffic=0"])
    normalized = weights.normalized("heat.hard")
    assert abs(sum(normalized.values()) - 1.0) < 1e-9


def test_overrides_do_not_mutate_shared_state():
    base = load_weights()
    derived = base.with_overrides(["compose.fit=9.0"])
    assert base.f("compose.fit", 0) != 9.0
    assert derived.f("compose.fit", 0) == 9.0


def test_to_yaml_roundtrips():
    weights = load_weights("discovery")
    parsed = yaml.safe_load(weights.to_yaml())
    assert parsed["compose"]["fit"] == weights.f("compose.fit", 0)


def test_missing_key_returns_documented_default():
    """A partially populated custom file must degrade, not crash."""
    weights = load_weights()
    assert weights.f("totally.absent.key", 0.42) == 0.42
    assert weights.i("totally.absent.key", 7) == 7
    assert weights.b("totally.absent.key", True) is True
