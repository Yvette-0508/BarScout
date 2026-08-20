"""Database schema.

Design rules that the rest of the codebase depends on:

1.  ``AvailabilitySnapshot`` is append-only. It stores the raw payload we saw at
    a point in time. We never mutate or delete it, because the scoring formula
    *will* change several times and we want to be able to recompute history.
2.  ``SlotObservation`` is derived from snapshots (first_seen / last_seen per
    slot). This is where every scarcity feature ultimately comes from.
3.  ``ReservationModel`` is a first-class enum, not a nullable field. Many of the
    best bars do not take reservations at all; treating that as "missing data"
    silently deletes them from the ranking.
"""

from __future__ import annotations

from datetime import date, datetime, time, timezone
from enum import Enum

from sqlmodel import JSON, Column, Field, SQLModel, UniqueConstraint


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ReservationModel(str, Enum):
    """How (or whether) a venue can be booked.

    ``WALKIN_ONLY`` venues will *never* produce availability data. Their heat
    score is computed from reputation and foot traffic only, and the UI must
    show them in their own lane rather than filtering them out.
    """

    RESERVABLE = "reservable"       # tables bookable, availability pipeline applies
    HYBRID = "hybrid"               # walk-in bar + bookable tables (most common in NYC)
    WALKIN_ONLY = "walkin_only"     # no reservations, ever
    UNKNOWN = "unknown"


class Source(str, Enum):
    GOOGLE_PLACES = "google_places"
    YELP = "yelp"
    BESTTIME = "besttime"
    AWARDS = "awards"
    RESY = "resy"
    SEVENROOMS = "sevenrooms"
    OPENTABLE = "opentable"
    TOCK = "tock"
    MANUAL = "manual"


class Venue(SQLModel, table=True):
    """Canonical venue entity. One row per real-world bar."""

    __tablename__ = "venue"

    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(index=True)
    slug: str = Field(index=True, unique=True)

    lat: float
    lng: float
    city: str = Field(index=True)
    neighborhood: str | None = Field(default=None, index=True)
    address: str | None = None

    category: str | None = None
    price_level: int | None = Field(default=None, description="1-4, Google convention")
    reservation_model: ReservationModel = Field(default=ReservationModel.UNKNOWN)

    # Reported seats. Used to normalise scarcity: a 12-seat bar selling out is
    # structural, a 200-seat rooftop selling out is news. Without this, a
    # scarcity ranking degenerates into a ranking of "smallest venue".
    capacity_seats: int | None = None

    # Per-source identifiers, e.g. {"google_places": "ChIJ...", "resy": "1234"}.
    source_ids: dict[str, str] = Field(default_factory=dict, sa_column=Column(JSON))

    first_seen: datetime = Field(default_factory=utcnow)
    last_seen: datetime = Field(default_factory=utcnow)
    active: bool = Field(default=True)


class VenueAlias(SQLModel, table=True):
    """Alternative names encountered while resolving entities across sources."""

    __tablename__ = "venue_alias"
    __table_args__ = (UniqueConstraint("venue_id", "alias", name="uq_venue_alias"),)

    id: int | None = Field(default=None, primary_key=True)
    venue_id: int = Field(foreign_key="venue.id", index=True)
    alias: str = Field(index=True)
    source: Source


class MetricSnapshot(SQLModel, table=True):
    """Point-in-time reputation reading. The delta between snapshots is what
    gives us review-count velocity (the "momentum" term)."""

    __tablename__ = "metric_snapshot"

    id: int | None = Field(default=None, primary_key=True)
    venue_id: int = Field(foreign_key="venue.id", index=True)
    source: Source
    captured_at: datetime = Field(default_factory=utcnow, index=True)

    rating: float | None = None
    review_count: int | None = None
    price_level: int | None = None
    extra: dict = Field(default_factory=dict, sa_column=Column(JSON))


class AvailabilitySnapshot(SQLModel, table=True):
    """Raw, append-only record of what a booking platform showed us."""

    __tablename__ = "availability_snapshot"

    id: int | None = Field(default=None, primary_key=True)
    venue_id: int = Field(foreign_key="venue.id", index=True)
    source: Source
    captured_at: datetime = Field(default_factory=utcnow, index=True)

    service_date: date = Field(index=True)
    party_size: int

    slots: list[dict] = Field(default_factory=list, sa_column=Column(JSON))
    raw: dict = Field(default_factory=dict, sa_column=Column(JSON))


class SlotObservation(SQLModel, table=True):
    """Derived slot lifetime. ``last_seen - first_seen`` is the survival time
    that drives the half-life feature; a slot that reappears after vanishing is
    a cancellation, which drives the "just opened up" alert."""

    __tablename__ = "slot_observation"
    __table_args__ = (
        UniqueConstraint(
            "venue_id", "service_date", "slot_time", "party_size", "table_type",
            name="uq_slot_identity",
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    venue_id: int = Field(foreign_key="venue.id", index=True)
    source: Source

    service_date: date = Field(index=True)
    slot_time: time
    party_size: int
    table_type: str = Field(default="")

    first_seen: datetime
    last_seen: datetime
    disappeared_at: datetime | None = None
    reappearances: int = Field(default=0)


class Award(SQLModel, table=True):
    """Curated list membership (50 Best, Michelin, Eater 38, ...).

    High signal-to-noise and cheap to maintain by hand, but slow-moving: a list
    published once a year cannot tell you what is hot this weekend. Used as a
    quality gate and cold-start prior, never as the primary ranking signal.
    """

    __tablename__ = "award"
    __table_args__ = (
        UniqueConstraint("venue_id", "list_name", "year", name="uq_award_entry"),
    )

    id: int | None = Field(default=None, primary_key=True)
    venue_id: int = Field(foreign_key="venue.id", index=True)
    list_name: str
    year: int
    rank: int | None = None
    note: str | None = None


# ---------------------------------------------------------------------------
# Evidence layer
#
# Everything above measures *demand*. The tables below exist to answer two
# different questions: "is this the kind of place I asked for?" (style) and "is
# this popularity real?" (trust). Both need the actual words people wrote and
# the actual photos of the room — a star rating carries neither.
# ---------------------------------------------------------------------------


class ReviewDocument(SQLModel, table=True):
    """One review, kept as text.

    Retained because aggregate ratings are nearly useless for both style
    matching and manipulation detection. "4.6 stars" cannot tell you a room is
    too loud for a conversation, and it cannot tell you forty reviews arrived in
    one afternoon in the same voice.
    """

    __tablename__ = "review_document"
    __table_args__ = (
        UniqueConstraint("source", "external_id", name="uq_review_external"),
    )

    id: int | None = Field(default=None, primary_key=True)
    venue_id: int = Field(foreign_key="venue.id", index=True)
    source: Source
    external_id: str = Field(index=True)

    published_at: datetime | None = Field(default=None, index=True)
    fetched_at: datetime = Field(default_factory=utcnow)
    rating: float | None = None
    text: str = ""
    language: str | None = None

    # Reviewer provenance. A wall of five-star reviews from single-review
    # accounts is the cheapest form of manufactured hype there is.
    author_hash: str | None = Field(default=None, index=True, description="Salted, not PII")
    author_review_count: int | None = None
    author_is_local_guide: bool | None = None

    extra: dict = Field(default_factory=dict, sa_column=Column(JSON))


class EditorialMention(SQLModel, table=True):
    """A write-up in press, a guide, or a curated list.

    Editorial coverage is the cheapest signal on the board to manufacture — a PR
    retainer buys it. Tracked precisely so it can be used as a *contrast*: heavy
    press with no corresponding crowd or booking pressure is a manufactured-hype
    fingerprint, not a recommendation.
    """

    __tablename__ = "editorial_mention"
    __table_args__ = (UniqueConstraint("venue_id", "url", name="uq_editorial_url"),)

    id: int | None = Field(default=None, primary_key=True)
    venue_id: int = Field(foreign_key="venue.id", index=True)
    publication: str
    url: str
    published_at: datetime | None = Field(default=None, index=True)
    title: str | None = None
    excerpt: str | None = None
    is_paid_placement: bool | None = Field(
        default=None, description="Sponsored/advertorial where detectable"
    )


class PhotoKind(str, Enum):
    USER = "user"                 # snapped by a customer
    PROFESSIONAL = "professional" # venue/PR supplied, styled
    UNKNOWN = "unknown"


class VenuePhoto(SQLModel, table=True):
    """A photo plus whatever a vision model read out of it.

    Two jobs. First, environment attributes the text never states: how dark the
    room is, whether seating is bar stools or booths, how packed it looks.
    Second, an authenticity check — a venue whose entire photo set is glossy and
    professionally lit, with no customer snapshots, is being marketed rather
    than visited.
    """

    __tablename__ = "venue_photo"
    __table_args__ = (UniqueConstraint("venue_id", "source_ref", name="uq_photo_ref"),)

    id: int | None = Field(default=None, primary_key=True)
    venue_id: int = Field(foreign_key="venue.id", index=True)
    source: Source
    source_ref: str = Field(description="Provider photo name/id, not a hotlink")

    width: int | None = None
    height: int | None = None
    kind: PhotoKind = Field(default=PhotoKind.UNKNOWN)
    captured_at: datetime | None = None
    analyzed_at: datetime | None = None

    # Structured read-out from the vision model, e.g.
    # {"brightness": 0.15, "crowd_density": 0.8, "seating": ["bar_stools"], ...}
    attributes: dict = Field(default_factory=dict, sa_column=Column(JSON))
    caption: str | None = Field(default=None, description="Model description of the room")


class VibeProfile(SQLModel, table=True):
    """A venue's style, on named axes, with the evidence that produced it.

    Deliberately interpretable rather than a bare embedding: the user has to be
    able to see *why* a bar matched "quiet, intimate, good for conversation",
    and we have to be able to debug it when it is wrong. The embedding is kept
    alongside for nuance the fixed axes miss.
    """

    __tablename__ = "vibe_profile"

    id: int | None = Field(default=None, primary_key=True)
    venue_id: int = Field(foreign_key="venue.id", index=True, unique=True)
    computed_at: datetime = Field(default_factory=utcnow)

    # axis name -> 0.0..1.0
    axes: dict = Field(default_factory=dict, sa_column=Column(JSON))
    # axis name -> 0.0..1.0 confidence, driven by how much evidence existed
    confidence: dict = Field(default_factory=dict, sa_column=Column(JSON))
    tags: list[str] = Field(default_factory=list, sa_column=Column(JSON))

    summary: str | None = Field(default=None, description="One-line human description")
    evidence: dict = Field(
        default_factory=dict,
        sa_column=Column(JSON),
        description="Counts and quoted snippets backing each axis",
    )
    embedding: list[float] | None = Field(default=None, sa_column=Column(JSON))


class TrustAssessment(SQLModel, table=True):
    """How much of this venue's apparent popularity we believe.

    Kept separate from the heat score on purpose. Trust is not another kind of
    popularity to average in — it is a discount applied to the popularity
    signals that are cheap to fake, and it leaves the expensive ones alone.
    """

    __tablename__ = "trust_assessment"

    id: int | None = Field(default=None, primary_key=True)
    venue_id: int = Field(foreign_key="venue.id", index=True)
    computed_at: datetime = Field(default_factory=utcnow, index=True)

    trust: float = Field(description="0.0-1.0 multiplier on fakeable signals")
    flags: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    features: dict = Field(default_factory=dict, sa_column=Column(JSON))
    notes: str | None = None


class VenueScore(SQLModel, table=True):
    """Materialised score so rankings are reproducible and auditable.

    Every feature is stored alongside the final number. When someone asks "why
    is this bar ranked third", the answer has to be inspectable.
    """

    __tablename__ = "venue_score"

    id: int | None = Field(default=None, primary_key=True)
    venue_id: int = Field(foreign_key="venue.id", index=True)
    computed_at: datetime = Field(default_factory=utcnow, index=True)

    # The four axes are stored separately and never collapsed on write. A single
    # blended number cannot answer "did this rank high because it fits me, or
    # because it is impossible to book?" — and those are different answers.
    fit: float | None = Field(default=None, description="0-1 match to the query")
    heat: float = Field(description="Composite demand, 0-100")
    trust: float | None = Field(default=None, description="0-1 authenticity multiplier")
    reputation: float = Field(description="Bayesian-shrunk rating, 0-5")

    scarcity: float | None = None
    momentum: float | None = None
    traffic: float | None = None

    history_days: int = Field(default=0, description="Drives cold-start degradation")
    mode: str = Field(default="cold", description="cold | warming | full")
    features: dict = Field(default_factory=dict, sa_column=Column(JSON))
