"""Seeding venues.

Runs without any credential by design: the award CSVs alone are enough to
produce a real, if coarse, starting set. Venues seeded this way get their
neighbourhood's centroid as a placeholder location, clearly marked, and are
upgraded to a precise one the first time Google Places resolves them.

Approximate-but-labelled beats empty. A tool that requires a billing account
before it prints anything is a tool nobody evaluates.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from sqlmodel import select

from ..adapters.official.awards import AwardRecord, AwardsAdapter
from ..cities import City
from ..config import settings
from ..db import init_db, session_scope
from ..models import Award, ReservationModel, Source, Venue, VenueAlias


def slugify(name: str) -> str:
    normalized = unicodedata.normalize("NFKD", name)
    ascii_only = normalized.encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_only.lower()).strip("-")


def normalize_name(name: str) -> str:
    """Aggressive normalisation for matching across sources.

    Strips the noise that differs between platforms — leading articles, the word
    "bar", punctuation, ampersand spelling — so "The Sip & Guzzle" and
    "Sip and Guzzle" collapse to the same key.
    """
    lowered = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    lowered = lowered.replace("&", " and ")
    lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
    tokens = [t for t in lowered.split() if t not in {"the", "a", "an"}]
    if len(tokens) > 1 and tokens[-1] in {"bar", "lounge", "cocktails", "cocktail"}:
        tokens = tokens[:-1]
    return " ".join(tokens)


@dataclass
class SeedResult:
    created: int = 0
    updated: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)


def seed_city(city: City, *, discover: bool = False) -> SeedResult:
    init_db()
    result = SeedResult()
    records = AwardsAdapter().load(city.key)

    with session_scope() as session:
        for record in records:
            venue, created = _upsert_award_venue(session, city, record, result)
            if venue is None:
                continue
            result.created += int(created)
            result.updated += int(not created)
            _attach_award(session, venue, record)

    if discover:
        _discover(city, result)
    return result


def _upsert_award_venue(session, city: City, record: AwardRecord, result: SeedResult):
    slug = slugify(record.name)
    existing = session.exec(select(Venue).where(Venue.slug == slug)).first()

    hood = record.neighborhood
    if hood and hood not in city.neighborhoods:
        result.skipped.append((record.name, f"unknown neighborhood '{hood}'"))
        hood = None

    if existing:
        # Curated reservation models are authoritative: they are hand-checked,
        # and getting this wrong is costly in both directions — a mislabelled
        # walk-in bar sits forever in a pipeline that can never produce a slot.
        if record.reservation_model is not ReservationModel.UNKNOWN:
            existing.reservation_model = record.reservation_model
        if hood and not existing.neighborhood:
            existing.neighborhood = hood
        session.add(existing)
        return existing, False

    if hood:
        center = city.neighborhoods[hood].bbox.center
        lat, lng = center.lat, center.lng
        precision = "neighborhood"
    else:
        center = city.envelope().center
        lat, lng = center.lat, center.lng
        precision = "city"

    venue = Venue(
        name=record.name,
        slug=slug,
        lat=lat,
        lng=lng,
        city=city.key,
        neighborhood=hood,
        category="bar",
        reservation_model=record.reservation_model,
        source_ids={},
    )
    venue.source_ids = {"awards": f"{record.list_name}:{record.year}:{record.rank}"}
    session.add(venue)
    session.flush()

    session.add(VenueAlias(venue_id=venue.id, alias=normalize_name(record.name), source=Source.AWARDS))
    if precision != "exact":
        result.skipped.append(
            (record.name, f"{precision}-level coordinates until Places resolves it")
        )
    return venue, True


def _attach_award(session, venue: Venue, record: AwardRecord) -> None:
    existing = session.exec(
        select(Award).where(
            Award.venue_id == venue.id,
            Award.list_name == record.list_name,
            Award.year == record.year,
        )
    ).first()
    if existing:
        existing.rank = record.rank
        existing.note = record.note
        session.add(existing)
        return
    session.add(
        Award(
            venue_id=venue.id,
            list_name=record.list_name,
            year=record.year,
            rank=record.rank,
            note=record.note,
        )
    )


def _discover(city: City, result: SeedResult) -> None:
    if not settings.google_places_key:
        result.skipped.append(("--discover", "no BARSCOUT_GOOGLE_PLACES_KEY configured"))
        return

    from ..adapters.official.google_places import GooglePlacesAdapter
    from .resolve import resolve_discovered

    adapter = GooglePlacesAdapter(settings.google_places_key)
    for key, hood in city.neighborhoods.items():
        try:
            found = adapter.discover(hood.bbox)
        except Exception as exc:  # noqa: BLE001
            result.skipped.append((key, f"discovery failed: {exc}"))
            continue
        created, updated = resolve_discovered(found, city, default_neighborhood=key)
        result.created += created
        result.updated += updated
