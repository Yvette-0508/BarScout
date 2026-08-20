"""The adapter contract.

Adding a new data source means writing one file that satisfies this protocol.
Adapters are deliberately dumb: they translate a remote API into our dataclasses
and do nothing else. No scoring, no persistence, no cross-source reasoning —
that keeps a platform changing its API from breaking anything but one file.

Adapters live in one of three namespaces:

``adapters/official/``
    Documented, terms-compliant APIs. Enabled whenever a key is present.

``adapters/community/``
    Endpoints that a platform's own web client calls but does not document.
    Automated access generally violates the platform's Terms of Service, so
    these are **disabled by default** and gated behind an explicit opt-in.

``adapters/vendor/``
    Paid third-party resellers. The user brings their own key and accepts the
    vendor's terms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time
from typing import Protocol, runtime_checkable

from ..geo import BBox
from ..models import ReservationModel, Source


@dataclass(slots=True)
class DiscoveredVenue:
    """A venue as one source sees it, before entity resolution."""

    source: Source
    source_id: str
    name: str
    lat: float
    lng: float
    address: str | None = None
    category: str | None = None
    price_level: int | None = None
    reservation_model: ReservationModel = ReservationModel.UNKNOWN
    rating: float | None = None
    review_count: int | None = None
    extra: dict = field(default_factory=dict)


@dataclass(slots=True)
class Metrics:
    """A reputation reading at a point in time."""

    source: Source
    captured_at: datetime
    rating: float | None = None
    review_count: int | None = None
    price_level: int | None = None
    extra: dict = field(default_factory=dict)


@dataclass(slots=True)
class Slot:
    """One bookable time on one service date."""

    slot_time: time
    party_size: int
    table_type: str = ""
    raw: dict = field(default_factory=dict)


@dataclass(slots=True)
class AvailabilityResult:
    source: Source
    service_date: date
    party_size: int
    captured_at: datetime
    slots: list[Slot] = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    @property
    def is_bookable(self) -> bool:
        return bool(self.slots)


@runtime_checkable
class Adapter(Protocol):
    """Every source implements whichever of these three it can. A source that
    only knows about reputation simply raises ``NotSupported`` for availability."""

    name: str
    source: Source
    tier: str  # "official" | "community" | "vendor"

    def discover(self, bbox: BBox, **kwargs) -> list[DiscoveredVenue]: ...

    def enrich(self, source_id: str, **kwargs) -> Metrics: ...

    def availability(
        self, source_id: str, service_date: date, party_size: int, **kwargs
    ) -> AvailabilityResult: ...


class NotSupported(NotImplementedError):
    """Raised when an adapter is asked for a capability it does not have."""


class BaseAdapter:
    """Convenience base so adapters only implement what they support."""

    name: str = "base"
    source: Source = Source.MANUAL
    tier: str = "official"

    def discover(self, bbox: BBox, **kwargs) -> list[DiscoveredVenue]:
        raise NotSupported(f"{self.name} cannot discover venues")

    def enrich(self, source_id: str, **kwargs) -> Metrics:
        raise NotSupported(f"{self.name} cannot enrich venues")

    def availability(
        self, source_id: str, service_date: date, party_size: int, **kwargs
    ) -> AvailabilityResult:
        raise NotSupported(f"{self.name} cannot report availability")
