"""Style / atmosphere modelling.

Two decisions shape this module.

**Named axes, not a bare embedding.** A pure vector-similarity approach can
retrieve well but cannot explain itself, cannot be debugged when it is wrong,
and cannot be partially constrained. Named axes let the ranker say "matched on
quiet + intimate, ignored price because you did not mention it", which is both
the feature the user wants and the thing that makes the system fixable. An
embedding is kept alongside for nuance the fixed axes miss.

**Masked comparison.** A query only constrains the axes it actually mentions.
Asking for "quiet" must not silently penalise a bright room. Scoring an
unmentioned axis is the single most common way a vibe matcher produces results
that are technically similar and practically wrong.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class Axis:
    """One interpretable style dimension, always oriented 0 -> 1.

    Pure metadata: no vocabulary. The words that map language onto this axis
    live in ``locales/*.yaml`` and are loaded by :mod:`barscout.lexicon`, so the
    scoring engine never has to change to fix a cue word or add a language.
    """

    key: str
    low: str
    high: str
    description: str


AXES: tuple[Axis, ...] = (
    Axis(
        "energy", "quiet", "loud",
        "Ambient volume and buzz. The axis people most often mean by 'vibe'.",
    ),
    Axis(
        "intimacy", "communal", "intimate",
        "Whether the room is built for mingling or for a table of two.",
    ),
    Axis(
        "formality", "dive", "upscale",
        "Dive bar through to jacket-and-reservation.",
    ),
    Axis(
        "craft", "simple", "craft-obsessed",
        "Beer-and-a-shot through to tweezers-and-clarified-milk-punch.",
    ),
    Axis(
        "novelty", "classic", "experimental",
        "Timeless institution through to whatever opened last month.",
    ),
    Axis(
        "brightness", "dark", "bright",
        "Light level. Dark reads intimate; bright reads casual and daytime.",
    ),
    Axis(
        "density", "spacious", "packed",
        "How tight the room feels when full.",
    ),
    Axis(
        "scene", "neighborhood", "destination",
        "A local you return to, versus a place people travel across town to be seen at.",
    ),
    Axis(
        "view", "no view", "view-driven",
        "Whether the room's selling point is what is outside the window.",
    ),
)

AXIS_BY_KEY: dict[str, Axis] = {axis.key: axis for axis in AXES}
AXIS_KEYS: tuple[str, ...] = tuple(axis.key for axis in AXES)

# Categorical descriptors. Kept separate from axes because they are set
# membership, not position on a scale — a bar either pours sake or it does not.
DRINK_TAGS = (
    "cocktails", "natural_wine", "wine", "whisky", "japanese_whisky", "sake",
    "mezcal", "agave", "beer", "sherry", "amaro", "non_alcoholic",
)
SETTING_TAGS = (
    "bar_seats", "booths", "tables", "patio", "rooftop", "garden", "basement",
    "counter_service", "standing_room", "fireplace", "live_music", "dj",
    "no_phones", "walk_in_friendly", "food_program", "late_night",
)
OCCASION_TAGS = (
    "date", "group", "solo", "business", "pre_dinner", "post_dinner",
    "celebration", "first_date", "catch_up",
)
ALL_TAGS = DRINK_TAGS + SETTING_TAGS + OCCASION_TAGS


@dataclass(slots=True)
class VibeVector:
    """A point in style space. ``axes`` is sparse: absent means unconstrained.

    That sparseness is the whole point on the query side, and it is why a plain
    cosine distance is the wrong tool here.
    """

    axes: dict[str, float] = field(default_factory=dict)
    confidence: dict[str, float] = field(default_factory=dict)
    tags: set[str] = field(default_factory=set)

    def get(self, key: str) -> float | None:
        return self.axes.get(key)

    def with_axis(self, key: str, value: float, confidence: float = 1.0) -> VibeVector:
        if key not in AXIS_BY_KEY:
            raise KeyError(f"Unknown vibe axis '{key}'")
        self.axes[key] = _clamp01(value)
        self.confidence[key] = _clamp01(confidence)
        return self

    def describe(self) -> str:
        """Human-readable summary of the constrained axes only."""
        parts = []
        for key, value in sorted(self.axes.items()):
            axis = AXIS_BY_KEY[key]
            if value <= 0.35:
                parts.append(axis.low)
            elif value >= 0.65:
                parts.append(axis.high)
            else:
                parts.append(f"mid-{axis.key}")
        if self.tags:
            parts.extend(sorted(self.tags))
        return ", ".join(parts) if parts else "unconstrained"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass(slots=True)
class FitResult:
    """A fit score with the reasoning attached, so the UI can justify a match."""

    score: float
    matched: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)
    tag_hits: list[str] = field(default_factory=list)
    tag_misses: list[str] = field(default_factory=list)

    def explain(self) -> str:
        bits = []
        if self.matched:
            bits.append("matched " + ", ".join(self.matched))
        if self.tag_hits:
            bits.append("has " + ", ".join(self.tag_hits))
        if self.missed:
            bits.append("off on " + ", ".join(self.missed))
        if self.tag_misses:
            bits.append("missing " + ", ".join(self.tag_misses))
        return "; ".join(bits) or "no style constraints given"


def fit(
    query: VibeVector,
    venue: VibeVector,
    *,
    tag_weight: float = 0.35,
    tolerance: float = 0.25,
    unknown_axis_penalty: float = 0.15,
) -> FitResult:
    """Score how well ``venue`` matches ``query``.

    Only axes present in ``query`` are compared. Each contributes a similarity
    in [0, 1] based on distance, weighted by how confident we are in the
    *venue's* value — a venue we know little about should not be confidently
    ranked either up or down.

    ``unknown_axis_penalty`` handles the case where the user constrained an axis
    we have no reading for: mild discount rather than exclusion, because
    silently dropping unmeasured venues biases results toward well-documented
    tourist bars and away from exactly the quiet local places people are
    usually asking for.
    """
    if not query.axes and not query.tags:
        return FitResult(score=1.0)

    axis_score = 0.0
    axis_weight = 0.0
    result = FitResult(score=0.0)

    for key, wanted in query.axes.items():
        axis = AXIS_BY_KEY[key]
        actual = venue.axes.get(key)
        # How strongly the user expressed this axis: an explicit extreme
        # ("dead quiet") should dominate a mild preference.
        emphasis = query.confidence.get(key, 1.0)

        if actual is None:
            axis_score += (1.0 - unknown_axis_penalty) * emphasis
            axis_weight += emphasis
            result.ignored.append(f"{axis.key} (unknown)")
            continue

        distance = abs(wanted - actual)
        # Gaussian falloff: inside `tolerance` is essentially a match, and the
        # penalty grows smoothly rather than falling off a cliff.
        similarity = math.exp(-((distance / max(tolerance, 1e-6)) ** 2) / 2)

        # Shrink toward the "unknown" score in proportion to our uncertainty
        # about the venue. A reading we barely believe should behave like no
        # reading at all, in *both* directions — it must not confidently sink a
        # venue any more than it should confidently promote one. Doing this by
        # re-weighting alone silently fails whenever the query constrains a
        # single axis, because the weight then cancels in the normalisation.
        venue_conf = venue.confidence.get(key, 0.6)
        neutral = 1.0 - unknown_axis_penalty
        effective = venue_conf * similarity + (1.0 - venue_conf) * neutral

        axis_score += effective * emphasis
        axis_weight += emphasis

        label = f"{axis.key}={_pole_label(axis, actual)}"
        if venue_conf < 0.25:
            result.ignored.append(f"{axis.key} (low confidence)")
        else:
            (result.matched if similarity >= 0.6 else result.missed).append(label)

    axis_component = axis_score / axis_weight if axis_weight else 1.0

    if query.tags:
        hits = query.tags & venue.tags
        result.tag_hits = sorted(hits)
        result.tag_misses = sorted(query.tags - venue.tags)
        tag_component = len(hits) / len(query.tags)
    else:
        tag_component = None

    if tag_component is None:
        result.score = axis_component
    elif not query.axes:
        result.score = tag_component
    else:
        result.score = (1 - tag_weight) * axis_component + tag_weight * tag_component

    result.score = _clamp01(result.score)
    return result


def _pole_label(axis: Axis, value: float) -> str:
    if value <= 0.35:
        return axis.low
    if value >= 0.65:
        return axis.high
    return "mid"


def aggregate_axis(
    readings: Iterable[tuple[float, float]],
) -> tuple[float | None, float]:
    """Combine multiple evidence readings of one axis into (value, confidence).

    ``readings`` is (value, weight) — weight reflecting how much that piece of
    evidence should count (a photo the model was sure about, a review that
    explicitly discusses volume, and so on).

    Confidence rises with total evidence weight but saturates, and is knocked
    down when the evidence disagrees: three reviews split between "so loud we
    left" and "lovely and quiet" should produce a mid value we do not trust,
    not a confident mid value.
    """
    pairs = [(v, w) for v, w in readings if w > 0]
    if not pairs:
        return None, 0.0

    total_weight = sum(w for _, w in pairs)
    mean = sum(v * w for v, w in pairs) / total_weight

    variance = sum(w * (v - mean) ** 2 for v, w in pairs) / total_weight
    dispersion_penalty = 1.0 - min(1.0, math.sqrt(variance) * 2.0)

    # Saturating in evidence volume: the 20th review adds much less than the 2nd.
    volume_confidence = 1.0 - math.exp(-total_weight / 3.0)

    confidence = _clamp01(volume_confidence * max(0.2, dispersion_penalty))
    return _clamp01(mean), confidence
