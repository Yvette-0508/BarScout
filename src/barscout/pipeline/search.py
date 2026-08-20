"""Assembling a search: pull candidates, score each axis, rank.

The only place that touches all four axes at once, so also where the honesty
about missing data lives. Each axis degrades independently: no review text means
`fit` falls back to a neutral value, no booking history means `heat` runs on a
reputation prior, no availability adapter means the lane is reported as
unchecked rather than empty. Every one of those states is surfaced in the output
instead of being silently rendered as a confident number.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from sqlmodel import select

from ..cities import City
from ..db import init_db, session_scope
from ..models import (
    AvailabilitySnapshot,
    Award,
    EditorialMention,
    MetricSnapshot,
    ReservationModel,
    ReviewDocument,
    TrustAssessment,
    Venue,
    VibeProfile,
)
from ..query import SearchIntent
from ..scoring import heat as heat_module
from ..scoring import rank as rank_module
from ..scoring import reputation as reputation_module
from ..scoring import scarcity as scarcity_module
from ..vibe import VibeVector, fit
from ..weights import Weights


@dataclass(slots=True)
class VenueBundle:
    """Everything loaded for one venue in one pass."""

    venue: Venue
    rating: float | None = None
    review_count: int | None = None
    award_ranks: list[int] = None  # type: ignore[assignment]
    award_note: str | None = None
    vibe: VibeVector = None  # type: ignore[assignment]
    trust: float = 1.0
    trust_flags: list[str] = None  # type: ignore[assignment]
    history_days: int = 0
    momentum: float | None = None
    editorial: float | None = None


def _load_bundles(session, intent: SearchIntent, city: City) -> list[VenueBundle]:
    statement = select(Venue).where(Venue.city == city.key, Venue.active == True)  # noqa: E712
    if intent.neighborhoods:
        statement = statement.where(Venue.neighborhood.in_(intent.neighborhoods))
    venues = session.exec(statement).all()

    bundles: list[VenueBundle] = []
    for venue in venues:
        if intent.price_max and venue.price_level and venue.price_level > intent.price_max:
            continue

        snapshot = session.exec(
            select(MetricSnapshot)
            .where(MetricSnapshot.venue_id == venue.id)
            .order_by(MetricSnapshot.captured_at.desc())
        ).first()

        awards = session.exec(select(Award).where(Award.venue_id == venue.id)).all()
        ranks = [a.rank for a in awards if a.rank is not None]
        note = None
        if awards:
            best = min(awards, key=lambda a: a.rank or 999)
            note = f"{best.list_name} #{best.rank}" if best.rank else best.list_name

        profile = session.exec(
            select(VibeProfile).where(VibeProfile.venue_id == venue.id)
        ).first()
        vibe = VibeVector()
        if profile:
            vibe.axes = dict(profile.axes or {})
            vibe.confidence = dict(profile.confidence or {})
            vibe.tags = set(profile.tags or [])

        assessment = session.exec(
            select(TrustAssessment)
            .where(TrustAssessment.venue_id == venue.id)
            .order_by(TrustAssessment.computed_at.desc())
        ).first()

        first_review = session.exec(
            select(ReviewDocument)
            .where(ReviewDocument.venue_id == venue.id)
            .order_by(ReviewDocument.published_at)
        ).first()
        history_days = 0
        if first_review and first_review.published_at:
            published = first_review.published_at
            if published.tzinfo is None:
                published = published.replace(tzinfo=timezone.utc)
            history_days = (datetime.now(timezone.utc) - published).days

        # Soft signals. Both are discounted by trust inside heat.compute, since
        # both are cheap to manufacture.
        from ..scoring.heat import editorial_to_unit, review_velocity_to_unit
        from .profile import _review_velocity_z

        momentum = review_velocity_to_unit(_review_velocity_z(session, venue.id))
        editorial_count = len(
            session.exec(
                select(EditorialMention).where(EditorialMention.venue_id == venue.id)
            ).all()
        )
        editorial = editorial_to_unit(editorial_count) if editorial_count else None

        bundles.append(
            VenueBundle(
                venue=venue,
                rating=snapshot.rating if snapshot else None,
                review_count=snapshot.review_count if snapshot else None,
                award_ranks=ranks,
                award_note=note,
                vibe=vibe,
                trust=assessment.trust if assessment else 1.0,
                trust_flags=list(assessment.flags) if assessment else [],
                history_days=history_days,
                momentum=momentum,
                editorial=editorial,
            )
        )
    return bundles


def _availability_state(
    session, bundle: VenueBundle, intent: SearchIntent
) -> rank_module.AvailabilityState:
    """Current bookability, read from the latest stored snapshot.

    ``checked=False`` when no availability adapter is enabled, which the ranker
    surfaces as a warning rather than as an empty result. Reporting "no
    availability" when we simply did not look would be worse than useless: it
    would read as a fact.
    """
    from ..adapters import available_adapters
    from .availability import recent_cancellations

    model = bundle.venue.reservation_model
    if model is ReservationModel.WALKIN_ONLY:
        return rank_module.AvailabilityState(
            has_slots=False, checked=True, reservation_model=model
        )

    has_booking_adapter = any(
        getattr(a, "tier", "official") in ("community", "vendor")
        for a in available_adapters().values()
    )

    window = intent.window
    if window is None:
        # No date given, so there is nothing to check against. Distinct from
        # "checked and found nothing".
        return rank_module.AvailabilityState(
            has_slots=False, checked=False, reservation_model=model
        )

    snapshot = session.exec(
        select(AvailabilitySnapshot)
        .where(
            AvailabilitySnapshot.venue_id == bundle.venue.id,
            AvailabilitySnapshot.service_date == window.service_date,
            AvailabilitySnapshot.party_size == intent.party_size,
        )
        .order_by(AvailabilitySnapshot.captured_at.desc())
    ).first()

    if snapshot is None:
        return rank_module.AvailabilityState(
            has_slots=False, checked=has_booking_adapter, reservation_model=model
        )

    in_window = [
        s
        for s in snapshot.slots
        if _slot_within(s.get("time"), window.start.isoformat(), window.end.isoformat())
    ]
    fresh = recent_cancellations(session, bundle.venue.id)
    newly_opened = any(
        obs.service_date == window.service_date
        and window.start <= obs.slot_time <= window.end
        for obs in fresh
    )

    return rank_module.AvailabilityState(
        has_slots=bool(in_window),
        slot_count=len(in_window),
        earliest=min((s["time"] for s in in_window), default=None),
        newly_opened=newly_opened,
        checked=True,
        reservation_model=model,
    )


def _slot_within(slot_time: str | None, start: str, end: str) -> bool:
    if not slot_time:
        return False
    return start[:5] <= slot_time[:5] <= end[:5]


@dataclass(slots=True)
class SearchOutcome:
    """Lanes plus enough bookkeeping to explain an empty result.

    "No results" has several very different causes — nothing seeded, everything
    gated out by a strict profile, no style evidence to match on — and telling
    the user the wrong one sends them to fix the wrong thing.
    """

    lanes: dict[str, list[rank_module.RankedVenue]]
    considered: int = 0
    gated_out: int = 0
    venues_with_vibe: int = 0

    @property
    def shown(self) -> int:
        return sum(len(v) for v in self.lanes.values())

    def diagnose(self) -> str:
        if self.shown:
            return ""
        if self.considered == 0:
            return (
                "No venues in the database for this city and filter.\n"
                "  barscout seed --city nyc"
            )
        if self.gated_out == self.considered:
            reasons = [
                f"all {self.considered} candidates were gated out",
                f"compose.min_fit={self.min_fit_hint}",
            ]
            if self.venues_with_vibe == 0:
                reasons.append(
                    "no venue has a style profile yet, so every fit score is the "
                    "neutral 'unknown' value — build profiles first, or lower "
                    "compose.min_fit"
                )
            return "; ".join(reasons)
        return f"{self.considered} considered, none matched the filters"

    min_fit_hint: float = 0.0


def run_search(
    intent: SearchIntent,
    city: City,
    weights: Weights,
    *,
    limit: int = 10,
) -> SearchOutcome:
    init_db()
    candidates: list[rank_module.Candidate] = []
    venues_with_vibe = 0

    with session_scope() as session:
        for bundle in _load_bundles(session, intent, city):
            if bundle.vibe and bundle.vibe.axes:
                venues_with_vibe += 1
            reputation = reputation_module.evaluate(
                bundle.rating,
                bundle.review_count,
                weights=weights,
                award_ranks=bundle.award_ranks or [],
            )

            fit_result = fit(
                intent.vibe,
                bundle.vibe or VibeVector(),
                tag_weight=weights.f("fit.tag_weight", 0.35),
                tolerance=weights.f("fit.tolerance", 0.25),
                unknown_axis_penalty=weights.f("fit.unknown_axis_penalty", 0.15),
            )

            # Real scarcity when we have booking history; an empty input
            # (score None) when we do not, which heat handles as cold start.
            from .availability import load_scarcity_input

            scarcity_input = load_scarcity_input(session, bundle.venue, city)
            scarcity_result = scarcity_module.compute(scarcity_input, weights)

            # Award rank as a cold-start prior, normalised so #1 ~ 1.0.
            prior = None
            if bundle.award_ranks:
                best = min(bundle.award_ranks)
                prior = max(0.0, 1.0 - (best - 1) / 100.0)
            elif reputation.raw_rating:
                prior = max(0.0, min(1.0, (reputation.score - 3.5) / 1.5))

            heat_result = heat_module.compute(
                heat_module.HeatInput(
                    scarcity=scarcity_result.score,
                    momentum=bundle.momentum,
                    editorial=bundle.editorial,
                    trust=bundle.trust,
                    reputation_prior=prior,
                    history_days=scarcity_input.history_days,
                ),
                weights,
            )

            candidates.append(
                rank_module.Candidate(
                    venue_id=bundle.venue.id,
                    name=bundle.venue.name,
                    neighborhood=bundle.venue.neighborhood,
                    fit=fit_result,
                    heat=heat_result,
                    trust=bundle.trust,
                    trust_flags=bundle.trust_flags or [],
                    reputation=reputation,
                    availability=_availability_state(session, bundle, intent),
                    award_note=bundle.award_note,
                )
            )

    lanes = rank_module.rank(
        candidates,
        weights,
        require_availability=False,  # Phase 0: nothing to filter on yet
        include_walkin=intent.include_walkin,
        limit=limit,
    )

    # Count survivors before the per-lane limit, so "gated out" means actually
    # rejected rather than merely truncated by --limit.
    survivors = sum(
        1 for c in candidates if rank_module.score_candidate(c, weights) is not None
    )
    return SearchOutcome(
        lanes=lanes,
        considered=len(candidates),
        gated_out=len(candidates) - survivors,
        venues_with_vibe=venues_with_vibe,
        min_fit_hint=weights.f("compose.min_fit", 0.25),
    )


def prime_dates(city: City, *, start: date | None = None, days: int = 21) -> list[date]:
    start = start or date.today()
    return [
        start + timedelta(days=i)
        for i in range(days)
        if (start + timedelta(days=i)).weekday() in city.prime_window.weekdays
    ]
