"""Entity resolution: deciding when two sources mean the same bar.

The least glamorous part of the system and reliably the biggest source of bad
data. Resy's "Sip & Guzzle" and Google's "Sip and Guzzle Bar" must collapse to
one row, while "Bar Snack" and "Snack Bar" three blocks apart must not.

Strategy, in order of confidence:

1. Exact match on a previously recorded source id.
2. Normalised-name match within a tight radius.
3. Fuzzy-name match within a tight radius, above a threshold.
4. Anything below threshold goes to ``config/overrides.yaml`` for a human.

Step 4 is not a failure mode, it is the design. Chasing the last few percent
with cleverer string metrics produces confident wrong merges, which are far
more damaging than an unmatched row: a bad merge silently attributes one bar's
reviews and availability to another, and nothing downstream can detect it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml
from rapidfuzz import fuzz
from sqlmodel import select

from ..adapters.base import DiscoveredVenue
from ..cities import City
from ..config import REPO_ROOT
from ..db import session_scope
from ..geo import LatLng, haversine_m
from ..models import ReservationModel, Venue, VenueAlias

log = logging.getLogger(__name__)

OVERRIDES_PATH = REPO_ROOT / "config" / "overrides.yaml"

# A bar is a point, not an area: 120m is generous for geocoding disagreement
# between platforms while still separating neighbours on the same block.
MATCH_RADIUS_M = 120.0
FUZZY_THRESHOLD = 88.0
# Same name, further away: plausible for a venue that moved or a second location.
WIDE_RADIUS_M = 400.0
WIDE_FUZZY_THRESHOLD = 96.0


@dataclass(slots=True)
class MatchResult:
    venue: Venue | None
    confidence: float
    method: str


def load_overrides(path: Path | None = None) -> dict:
    resolved = Path(path or OVERRIDES_PATH)
    if not resolved.exists():
        return {}
    return yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}


def find_match(session, candidate: DiscoveredVenue, city: City) -> MatchResult:
    from .seed import normalize_name

    source_key = candidate.source.value

    # 1. Known source id.
    for venue in session.exec(select(Venue).where(Venue.city == city.key)).all():
        if venue.source_ids.get(source_key) == candidate.source_id:
            return MatchResult(venue, 1.0, "source_id")

    normalized = normalize_name(candidate.name)
    point = LatLng(candidate.lat, candidate.lng)

    best: MatchResult = MatchResult(None, 0.0, "none")
    venues = session.exec(select(Venue).where(Venue.city == city.key)).all()

    for venue in venues:
        distance = haversine_m(point, LatLng(venue.lat, venue.lng))

        aliases = {
            a.alias
            for a in session.exec(select(VenueAlias).where(VenueAlias.venue_id == venue.id)).all()
        }
        aliases.add(normalize_name(venue.name))

        # 2. Exact normalised name nearby.
        if normalized in aliases and distance <= MATCH_RADIUS_M:
            return MatchResult(venue, 0.98, "exact_name_near")

        # 3. Fuzzy nearby.
        score = max((fuzz.token_set_ratio(normalized, alias) for alias in aliases), default=0.0)
        if distance <= MATCH_RADIUS_M and score >= FUZZY_THRESHOLD:
            confidence = 0.75 + 0.2 * (score - FUZZY_THRESHOLD) / (100 - FUZZY_THRESHOLD)
            if confidence > best.confidence:
                best = MatchResult(venue, confidence, f"fuzzy_near({score:.0f})")
        elif distance <= WIDE_RADIUS_M and score >= WIDE_FUZZY_THRESHOLD:
            if 0.7 > best.confidence:
                best = MatchResult(venue, 0.7, f"fuzzy_wide({score:.0f})")

        # A seeded venue sitting on a neighbourhood centroid has no real
        # location yet, so distance is meaningless — match on name alone and
        # let this discovery supply the true coordinates.
        if score >= FUZZY_THRESHOLD and _is_placeholder_location(venue, city):
            if 0.85 > best.confidence:
                best = MatchResult(venue, 0.85, f"placeholder_upgrade({score:.0f})")

    return best


def _is_placeholder_location(venue: Venue, city: City) -> bool:
    """True if the venue still carries a centroid rather than a real address."""
    for hood in city.neighborhoods.values():
        center = hood.bbox.center
        if abs(venue.lat - center.lat) < 1e-6 and abs(venue.lng - center.lng) < 1e-6:
            return True
    envelope = city.envelope().center
    return abs(venue.lat - envelope.lat) < 1e-6 and abs(venue.lng - envelope.lng) < 1e-6


def resolve_discovered(
    discovered: list[DiscoveredVenue],
    city: City,
    *,
    default_neighborhood: str | None = None,
    min_confidence: float = 0.7,
) -> tuple[int, int]:
    """Merge discoveries into the venue table. Returns (created, updated)."""
    from .seed import normalize_name, slugify

    overrides = load_overrides()
    alias_overrides: dict[str, str] = overrides.get("aliases", {}) or {}
    created = updated = 0

    with session_scope() as session:
        for candidate in discovered:
            if not candidate.name:
                continue

            forced_slug = alias_overrides.get(normalize_name(candidate.name))
            if forced_slug:
                venue = session.exec(select(Venue).where(Venue.slug == forced_slug)).first()
                match = MatchResult(venue, 1.0, "override") if venue else MatchResult(None, 0, "none")
            else:
                match = find_match(session, candidate, city)

            if match.venue and match.confidence >= min_confidence:
                _apply_update(session, match.venue, candidate, default_neighborhood)
                updated += 1
                continue

            if match.venue and match.confidence > 0:
                log.info(
                    "Ambiguous match for %r (best %.2f via %s) — creating separate row; "
                    "add to config/overrides.yaml if this is wrong",
                    candidate.name,
                    match.confidence,
                    match.method,
                )

            slug = slugify(candidate.name)
            if session.exec(select(Venue).where(Venue.slug == slug)).first():
                slug = f"{slug}-{candidate.source_id[:6].lower()}"

            venue = Venue(
                name=candidate.name,
                slug=slug,
                lat=candidate.lat,
                lng=candidate.lng,
                city=city.key,
                neighborhood=default_neighborhood,
                address=candidate.address,
                category=candidate.category,
                price_level=candidate.price_level,
                reservation_model=candidate.reservation_model,
            )
            venue.source_ids = {candidate.source.value: candidate.source_id}
            session.add(venue)
            session.flush()
            session.add(
                VenueAlias(
                    venue_id=venue.id,
                    alias=normalize_name(candidate.name),
                    source=candidate.source,
                )
            )
            created += 1

    return created, updated


def _apply_update(
    session, venue: Venue, candidate: DiscoveredVenue, default_neighborhood: str | None
) -> None:
    from .seed import normalize_name

    ids = dict(venue.source_ids)
    ids[candidate.source.value] = candidate.source_id
    venue.source_ids = ids

    # Precise coordinates always beat a placeholder centroid.
    if candidate.lat and candidate.lng:
        venue.lat, venue.lng = candidate.lat, candidate.lng
    venue.address = venue.address or candidate.address
    venue.category = venue.category or candidate.category
    if candidate.price_level is not None:
        venue.price_level = candidate.price_level
    if venue.neighborhood is None and default_neighborhood:
        venue.neighborhood = default_neighborhood

    # Never let a provider's weak `reservable` hint overwrite a curated value:
    # Google marks plenty of walk-in-only bars as reservable.
    if venue.reservation_model is ReservationModel.UNKNOWN:
        venue.reservation_model = candidate.reservation_model

    alias = normalize_name(candidate.name)
    exists = session.exec(
        select(VenueAlias).where(VenueAlias.venue_id == venue.id, VenueAlias.alias == alias)
    ).first()
    if not exists:
        session.add(VenueAlias(venue_id=venue.id, alias=alias, source=candidate.source))
    session.add(venue)
