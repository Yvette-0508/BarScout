"""Enrichment: pull reputation, review text and photos into the database.

This is the stage that turns a seeded name into something rankable. Until it
runs, `fit` and `trust` have nothing to read and every venue scores identically
on both.

Cost discipline matters because reviews and photos sit in Google's most
expensive field tier. Three defences:

* reputation is skipped while a snapshot is younger than ``reputation_ttl_days``
  — ratings move on a scale of months, so paying for them hourly is waste;
* evidence is fetched once per venue unless ``--refresh`` is passed;
* photos are capped by ``max_photos_per_venue`` and cached by content hash.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from sqlmodel import select

from ..adapters.official.google_places import GooglePlacesAdapter, PlaceEvidence
from ..config import settings
from ..db import init_db, session_scope
from ..models import (
    EditorialMention,
    MetricSnapshot,
    PhotoKind,
    ReviewDocument,
    Source,
    Venue,
    VenuePhoto,
)

log = logging.getLogger(__name__)


@dataclass
class EnrichReport:
    venues: int = 0
    metrics_written: int = 0
    reviews_written: int = 0
    photos_written: int = 0
    editorial_written: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{self.venues} venues | {self.metrics_written} metrics, "
            f"{self.reviews_written} reviews, {self.photos_written} photos, "
            f"{self.editorial_written} editorial"
        )


def _author_hash(display_name: str | None) -> str | None:
    """Salted, truncated hash of a reviewer name.

    We need reviewer *identity* to spot the same account reviewing repeatedly,
    but storing display names would be collecting personal data for no reason.
    The salt is the DB URL so hashes are not portable between installs.
    """
    if not display_name:
        return None
    salted = f"{settings.db_url}:{display_name}".encode()
    return hashlib.sha256(salted).hexdigest()[:32]


def _needs_metrics(session, venue: Venue, ttl_days: int) -> bool:
    latest = session.exec(
        select(MetricSnapshot)
        .where(MetricSnapshot.venue_id == venue.id, MetricSnapshot.source == Source.GOOGLE_PLACES)
        .order_by(MetricSnapshot.captured_at.desc())
    ).first()
    if latest is None:
        return True
    age = datetime.now(timezone.utc) - _aware(latest.captured_at)
    return age > timedelta(days=ttl_days)


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _store_evidence(session, venue: Venue, evidence: PlaceEvidence, report: EnrichReport) -> None:
    existing_reviews = {
        r.external_id
        for r in session.exec(
            select(ReviewDocument).where(ReviewDocument.venue_id == venue.id)
        ).all()
    }
    for review in evidence.reviews:
        if review.external_id in existing_reviews:
            continue
        session.add(
            ReviewDocument(
                venue_id=venue.id,
                source=Source.GOOGLE_PLACES,
                external_id=review.external_id,
                published_at=review.published_at,
                rating=review.rating,
                text=review.text,
                language=review.language,
                author_hash=_author_hash(review.author_display_name),
                author_review_count=review.author_review_count,
            )
        )
        report.reviews_written += 1

    existing_photos = {
        p.source_ref
        for p in session.exec(select(VenuePhoto).where(VenuePhoto.venue_id == venue.id)).all()
    }
    for photo in evidence.photos[: settings.max_photos_per_venue]:
        if photo.name in existing_photos:
            continue
        session.add(
            VenuePhoto(
                venue_id=venue.id,
                source=Source.GOOGLE_PLACES,
                source_ref=photo.name,
                width=photo.width,
                height=photo.height,
                # Attribution is a weak hint only; the real call is made by the
                # vision model looking at the image (see vision.py).
                kind=PhotoKind.PROFESSIONAL if photo.is_venue_attributed else PhotoKind.UNKNOWN,
            )
        )
        report.photos_written += 1

    if evidence.editorial_summary:
        url = f"google:place/{evidence.source_id}"
        already = session.exec(
            select(EditorialMention).where(
                EditorialMention.venue_id == venue.id, EditorialMention.url == url
            )
        ).first()
        if not already:
            session.add(
                EditorialMention(
                    venue_id=venue.id,
                    publication="Google editorial summary",
                    url=url,
                    excerpt=evidence.editorial_summary,
                )
            )
            report.editorial_written += 1


def enrich_city(
    city_key: str,
    *,
    limit: int | None = None,
    refresh: bool = False,
    with_evidence: bool = True,
) -> EnrichReport:
    """Fetch reputation and evidence for a city's venues."""
    init_db()
    report = EnrichReport()

    if not settings.google_places_key:
        report.errors.append(
            ("config", "BARSCOUT_GOOGLE_PLACES_KEY is not set — nothing to enrich with")
        )
        return report

    adapter = GooglePlacesAdapter(settings.google_places_key)
    ttl = settings.reputation_ttl_days

    with session_scope() as session:
        venues = session.exec(
            select(Venue).where(Venue.city == city_key, Venue.active == True)  # noqa: E712
        ).all()
        if limit:
            venues = venues[:limit]

        for venue in venues:
            place_id = venue.source_ids.get(Source.GOOGLE_PLACES.value)
            if not place_id:
                report.skipped.append(
                    (venue.name, "no Google place id — run `barscout seed --discover` first")
                )
                continue

            report.venues += 1

            try:
                if refresh or _needs_metrics(session, venue, ttl):
                    metrics = adapter.enrich(place_id)
                    session.add(
                        MetricSnapshot(
                            venue_id=venue.id,
                            source=Source.GOOGLE_PLACES,
                            captured_at=metrics.captured_at,
                            rating=metrics.rating,
                            review_count=metrics.review_count,
                            price_level=metrics.price_level,
                            extra=metrics.extra,
                        )
                    )
                    report.metrics_written += 1
                else:
                    report.skipped.append((venue.name, f"rating cached (<{ttl}d)"))
            except Exception as exc:  # noqa: BLE001 — one bad venue must not stop the run
                report.errors.append((venue.name, f"metrics: {exc}"))

            if not with_evidence:
                continue

            has_reviews = session.exec(
                select(ReviewDocument).where(ReviewDocument.venue_id == venue.id)
            ).first()
            if has_reviews and not refresh:
                report.skipped.append((venue.name, "evidence already fetched"))
                continue

            try:
                evidence = adapter.evidence(place_id)
                _store_evidence(session, venue, evidence, report)
            except Exception as exc:  # noqa: BLE001
                report.errors.append((venue.name, f"evidence: {exc}"))

    adapter.close()
    return report


def download_photos(city_key: str, *, limit_per_venue: int | None = None) -> tuple[int, int]:
    """Analyse stored photo references with the vision model.

    Returns (analysed, skipped). Requires a vision provider; without one this is
    a no-op rather than an error, since the environment axes simply fall back to
    review text.
    """
    from ..llm import get_vision
    from ..vision import PhotoCache, analyze_photo

    provider = get_vision()
    if provider is None:
        return 0, 0
    if not settings.google_places_key:
        return 0, 0

    init_db()
    adapter = GooglePlacesAdapter(settings.google_places_key)
    cache = PhotoCache()
    cap = limit_per_venue or settings.max_photos_per_venue
    analysed = skipped = 0

    with session_scope() as session:
        venues = session.exec(select(Venue).where(Venue.city == city_key)).all()
        for venue in venues:
            photos = session.exec(
                select(VenuePhoto).where(
                    VenuePhoto.venue_id == venue.id, VenuePhoto.analyzed_at == None  # noqa: E711
                )
            ).all()
            for photo in photos[:cap]:
                try:
                    image = adapter.photo_bytes(photo.source_ref)
                    analysis = analyze_photo(
                        image, photo.source_ref, provider=provider, cache=cache
                    )
                except Exception as exc:  # noqa: BLE001
                    log.warning("Photo analysis failed for %s: %s", venue.name, exc)
                    skipped += 1
                    continue

                if analysis is None:
                    skipped += 1
                    continue

                photo.attributes = analysis.attributes
                photo.caption = analysis.caption
                photo.analyzed_at = analysis.analyzed_at or datetime.now(timezone.utc)
                # The model's read of the image overrides Google's attribution.
                if analysis.kind is not PhotoKind.UNKNOWN:
                    photo.kind = analysis.kind
                session.add(photo)
                analysed += 1

    adapter.close()
    return analysed, skipped
