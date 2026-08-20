"""Turn stored evidence into vibe profiles and trust assessments.

Runs offline against the database — no network, no billing. That separation is
deliberate: fetching is expensive and rate-limited, whereas scoring gets
re-run every time the formula changes, which is often.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

from sqlmodel import select

from ..db import init_db, session_scope
from ..models import (
    EditorialMention,
    MetricSnapshot,
    PhotoKind,
    ReviewDocument,
    Source,
    TrustAssessment,
    Venue,
    VenuePhoto,
    VibeProfile,
)
from ..profiling import profile_from_evidence
from ..trust import ReviewRecord, TrustInput, assess
from ..vision import PhotoAnalysis, VenueVisionResult, aggregate
from ..weights import Weights, load_weights

log = logging.getLogger(__name__)


@dataclass
class ProfileReport:
    profiles_written: int = 0
    trust_written: int = 0
    flagged: list[tuple[str, float, list[str]]] = field(default_factory=list)
    thin_evidence: list[tuple[str, int]] = field(default_factory=list)

    def summary(self) -> str:
        return f"{self.profiles_written} vibe profiles, {self.trust_written} trust assessments"


def _vision_from_photos(photos: list[VenuePhoto]) -> VenueVisionResult | None:
    analysed = [p for p in photos if p.analyzed_at and p.attributes]
    if not analysed:
        return None
    return aggregate(
        [
            PhotoAnalysis(
                source_ref=p.source_ref,
                attributes=dict(p.attributes),
                kind=p.kind,
                caption=p.caption,
                analyzed_at=p.analyzed_at,
            )
            for p in analysed
        ]
    )


def _review_velocity_z(session, venue_id: int) -> float | None:
    """Recent review arrival rate against the venue's own baseline.

    Needs two snapshots to compute a rate at all, so it is ``None`` on a first
    run — which is correct: one measurement is not a trend.
    """
    snapshots = session.exec(
        select(MetricSnapshot)
        .where(MetricSnapshot.venue_id == venue_id, MetricSnapshot.review_count != None)  # noqa: E711
        .order_by(MetricSnapshot.captured_at)
    ).all()
    if len(snapshots) < 3:
        return None

    rates: list[float] = []
    for prev, curr in zip(snapshots, snapshots[1:], strict=False):
        days = max(0.5, (_aware(curr.captured_at) - _aware(prev.captured_at)).total_seconds() / 86400)
        delta = (curr.review_count or 0) - (prev.review_count or 0)
        rates.append(max(0.0, delta) / days)

    if len(rates) < 2:
        return None
    recent = rates[-1]
    baseline = sorted(rates[:-1])[len(rates[:-1]) // 2]
    spread = max(0.5, (max(rates[:-1]) - min(rates[:-1])) or 0.5)
    return (recent - baseline) / spread


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _professional_ratio(photos: list[VenuePhoto]) -> float | None:
    known = [p for p in photos if p.kind is not PhotoKind.UNKNOWN]
    if not known:
        return None
    return sum(1 for p in known if p.kind is PhotoKind.PROFESSIONAL) / len(known)


def build_profiles(
    city_key: str,
    *,
    weights: Weights | None = None,
    use_llm: bool = True,
    refresh: bool = False,
) -> ProfileReport:
    init_db()
    weights = weights or load_weights()
    report = ProfileReport()
    now = datetime.now(timezone.utc)

    with session_scope() as session:
        venues = session.exec(
            select(Venue).where(Venue.city == city_key, Venue.active == True)  # noqa: E712
        ).all()

        for venue in venues:
            reviews = session.exec(
                select(ReviewDocument).where(ReviewDocument.venue_id == venue.id)
            ).all()
            photos = session.exec(
                select(VenuePhoto).where(VenuePhoto.venue_id == venue.id)
            ).all()
            editorial = session.exec(
                select(EditorialMention).where(EditorialMention.venue_id == venue.id)
            ).all()

            if not reviews and not photos:
                report.thin_evidence.append((venue.name, 0))
                continue

            existing = session.exec(
                select(VibeProfile).where(VibeProfile.venue_id == venue.id)
            ).first()
            if existing and not refresh:
                continue

            # --- style ---------------------------------------------------
            vision = _vision_from_photos(photos)
            profile = profile_from_evidence(
                review_texts=[r.text for r in reviews if r.text],
                vision=vision,
                editorial_texts=[e.excerpt for e in editorial if e.excerpt],
                use_llm=use_llm,
            )

            row = existing or VibeProfile(venue_id=venue.id)
            row.computed_at = now
            row.axes = dict(profile.vibe.axes)
            row.confidence = dict(profile.vibe.confidence)
            row.tags = sorted(profile.vibe.tags)
            row.summary = profile.summary
            row.evidence = {
                "reviews": profile.evidence.review_count,
                "photos": profile.evidence.photo_count,
                "editorial": profile.evidence.editorial_count,
                "quotes": profile.evidence.quotes,
                "marketing_gap": profile.evidence.marketing_gap,
            }
            session.add(row)
            report.profiles_written += 1

            if len(reviews) < 5:
                report.thin_evidence.append((venue.name, len(reviews)))

            # --- authenticity --------------------------------------------
            recent_cutoff = now - timedelta(days=90)
            editorial_90d = sum(
                1
                for e in editorial
                if e.published_at and _aware(e.published_at) >= recent_cutoff
            )

            trust_result = assess(
                TrustInput(
                    reviews=[
                        ReviewRecord(
                            published_at=_aware(r.published_at) if r.published_at else None,
                            rating=r.rating,
                            text=r.text,
                            author_review_count=r.author_review_count,
                        )
                        for r in reviews
                    ],
                    venue_first_seen=_aware(venue.first_seen).date(),
                    review_velocity_z=_review_velocity_z(session, venue.id),
                    # Foot traffic requires the BestTime adapter; without it the
                    # strongest cross-modal check simply does not run, and the
                    # assessment renormalises over what is available.
                    traffic_z=None,
                    editorial_count_90d=editorial_90d,
                    professional_photo_ratio=_professional_ratio(photos),
                    as_of=date.today(),
                ),
                weights,
            )

            session.add(
                TrustAssessment(
                    venue_id=venue.id,
                    computed_at=now,
                    trust=trust_result.trust,
                    flags=trust_result.flags,
                    features=trust_result.features,
                    notes=trust_result.notes,
                )
            )
            report.trust_written += 1
            if trust_result.flags:
                report.flagged.append((venue.name, trust_result.trust, trust_result.flags))

    return report
