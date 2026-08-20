"""Final composition: Fit x Heat x Trust, gated on availability.

Geometric, not additive, and that is the important choice. An additive score
lets a scorching bar that is wrong for the occasion win on the strength of heat
alone — which is how every "trending near you" list ends up recommending a
nightclub to someone who asked for somewhere quiet to talk. These are
conjunctive requirements: the answer has to match the style *and* be in demand
*and* be believable. A product collapses when any factor collapses, which is the
behaviour we want.

Exponents in ``compose.*`` control how strongly each axis can veto. Raise
``compose.fit`` and style becomes near-absolute; drop ``compose.trust`` toward 0
and authenticity becomes advisory.

Availability is deliberately *not* an axis. It is a filter, because "has a table
at 8pm on Friday" is not a matter of degree. The subtlety is that heat is
computed from historical scarcity while availability is read from the current
snapshot — so a venue that normally vanishes but happens to have a table right
now scores at the very top. That is not a bug in the ranking; it is the product.
Usually it means someone just cancelled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import ReservationModel
from ..vibe import FitResult
from ..weights import Weights
from .heat import HeatResult
from .reputation import ReputationResult


@dataclass(slots=True)
class AvailabilityState:
    """Current bookability for the requested window."""

    has_slots: bool = False
    slot_count: int = 0
    earliest: str | None = None
    newly_opened: bool = False   # appeared within the last hour -> likely a cancellation
    checked: bool = True         # False when we could not look (no adapter enabled)
    reservation_model: ReservationModel = ReservationModel.UNKNOWN

    @property
    def is_walkin_only(self) -> bool:
        return self.reservation_model is ReservationModel.WALKIN_ONLY


@dataclass(slots=True)
class Candidate:
    venue_id: int
    name: str
    neighborhood: str | None = None
    fit: FitResult | None = None
    heat: HeatResult | None = None
    trust: float = 1.0
    trust_flags: list[str] = field(default_factory=list)
    reputation: ReputationResult | None = None
    availability: AvailabilityState = field(default_factory=AvailabilityState)
    award_note: str | None = None


@dataclass(slots=True)
class RankedVenue:
    venue_id: int
    name: str
    score: float
    fit: float
    heat: float
    trust: float
    neighborhood: str | None = None
    lane: str = "bookable"       # bookable | just_opened | walk_in | no_availability
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def explain(self) -> str:
        line = f"{self.name} — score {self.score:.3f} (fit {self.fit:.2f}, heat {self.heat:.0f}, trust {self.trust:.2f})"
        if self.reasons:
            line += "\n  why: " + "; ".join(self.reasons)
        if self.warnings:
            line += "\n  caution: " + "; ".join(self.warnings)
        return line


def _lane(state: AvailabilityState) -> str:
    if state.is_walkin_only:
        return "walk_in"
    if state.newly_opened and state.has_slots:
        return "just_opened"
    if state.has_slots:
        return "bookable"
    return "no_availability"


def score_candidate(candidate: Candidate, weights: Weights) -> RankedVenue | None:
    """Compose one candidate. Returns ``None`` if it fails a hard gate."""
    fit_score = candidate.fit.score if candidate.fit else 1.0
    heat_score = (candidate.heat.heat / 100.0) if candidate.heat else 0.0
    trust_score = max(0.0, min(1.0, candidate.trust))

    min_fit = weights.f("compose.min_fit", 0.25)
    min_trust = weights.f("compose.min_trust", 0.30)
    if fit_score < min_fit:
        return None
    if trust_score < min_trust:
        return None
    if candidate.reputation and not candidate.reputation.passes_gate:
        return None

    a = weights.f("compose.fit", 1.0)
    b = weights.f("compose.heat", 1.0)
    c = weights.f("compose.trust", 0.6)

    # Guard the zero case: 0 ** 0 is 1, which would let an axis with a zeroed
    # exponent resurrect a candidate that scored nothing on it.
    score = 1.0
    for value, exponent in ((fit_score, a), (heat_score, b), (trust_score, c)):
        if exponent <= 0:
            continue
        score *= max(value, 1e-6) ** exponent

    reasons: list[str] = []
    warnings: list[str] = []

    if candidate.fit and candidate.fit.matched:
        reasons.append("style: " + ", ".join(candidate.fit.matched))
    if candidate.fit and candidate.fit.tag_hits:
        reasons.append("has " + ", ".join(candidate.fit.tag_hits))
    if candidate.heat:
        if candidate.heat.hard is not None and candidate.heat.hard >= 0.6:
            reasons.append("hard to book historically")
        for note in candidate.heat.notes:
            warnings.append(note)
    if candidate.award_note:
        reasons.append(candidate.award_note)
    if candidate.availability.newly_opened:
        reasons.append("a slot opened up in the last hour — likely a cancellation")
    if candidate.trust_flags:
        warnings.extend(candidate.trust_flags)
    if candidate.fit and candidate.fit.missed:
        warnings.append("off on " + ", ".join(candidate.fit.missed))
    if candidate.availability.is_walkin_only:
        reasons.append("no reservations — walk-in only")
    if not candidate.availability.checked:
        warnings.append("availability not checked (no booking adapter enabled)")

    return RankedVenue(
        venue_id=candidate.venue_id,
        name=candidate.name,
        neighborhood=candidate.neighborhood,
        score=round(score, 6),
        fit=round(fit_score, 4),
        heat=round(candidate.heat.heat if candidate.heat else 0.0, 2),
        trust=round(trust_score, 4),
        lane=_lane(candidate.availability),
        reasons=reasons,
        warnings=warnings,
    )


def rank(
    candidates: list[Candidate],
    weights: Weights,
    *,
    require_availability: bool = True,
    include_walkin: bool = True,
    limit: int | None = None,
) -> dict[str, list[RankedVenue]]:
    """Score and bucket candidates into lanes.

    Lanes rather than one list, because the alternatives are not comparable.
    Walk-in-only bars can never produce a slot, so filtering on availability
    would delete a large share of the best bars in any city — for the cocktail-bar
    category specifically, several of the very best take no reservations at all.
    They are shown in their own lane with a "get there early" framing instead of
    being silently dropped.
    """
    scored = [rv for rv in (score_candidate(c, weights) for c in candidates) if rv]
    scored.sort(key=lambda rv: rv.score, reverse=True)

    lanes: dict[str, list[RankedVenue]] = {
        "just_opened": [],
        "bookable": [],
        "walk_in": [],
        "no_availability": [],
    }
    for venue in scored:
        lanes[venue.lane].append(venue)

    if not include_walkin:
        lanes["walk_in"] = []
    if require_availability:
        lanes["no_availability"] = []

    if limit:
        for key in lanes:
            lanes[key] = lanes[key][:limit]
    return lanes
