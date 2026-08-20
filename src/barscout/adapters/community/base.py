"""Shared machinery for availability adapters.

**Read this before enabling anything in this package.** These adapters call
endpoints that reservation platforms use internally but do not publish.
Automated access generally violates their Terms of Service, they can change
without notice, and they may rate-limit or block you. That is why the package is
off by default.

**Honest limitation, stated plainly.** The endpoint paths and payload shapes
below are best-effort reconstructions. They have *not* been verified against a
live response by the author of this code, and a platform's private API is
exactly the kind of thing that drifts. Assume the shape is wrong until you have
checked it:

    barscout probe resy --venue overstory --date 2026-09-11

which dumps the raw response so you can see what actually comes back.

Two design choices follow from that uncertainty:

**Tolerant parsing.** Rather than reaching into an assumed nesting like
``results.venues[0].slots[*].date.start``, :func:`extract_slots` walks the whole
payload looking for anything that resolves to a time. A platform reshuffling its
JSON then costs a shrug instead of a silent zero — and a silent zero is the worst
possible failure here, because "no availability" and "parser broke" look
identical downstream and one of them is a lie.

**HTTP separated from parsing.** Every adapter's parse function is pure and
tested against fixtures, so correcting a shape needs no credentials and no
network.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from typing import Any, Iterator

from ...config import settings
from ...models import Source
from ...ratelimit import PoliteClient
from ..base import AvailabilityResult, BaseAdapter, NotSupported, Slot

log = logging.getLogger(__name__)

# Keys whose values plausibly contain bookable times. Matched case-insensitively
# as substrings, so "reservationSlots" and "slot_times" both qualify.
SLOT_CONTAINER_HINTS = (
    "slot", "availability", "available", "times", "reservation", "seating", "shift",
)

# Keys that hold the time itself.
TIME_VALUE_HINTS = ("start", "time", "datetime", "date_time", "begin", "at")

# Keys that describe *which* table, used to separate bar seats from dining
# tables — a distinction that matters a lot for bars.
TABLE_TYPE_HINTS = ("type", "table", "seating", "area", "category", "config", "name")

_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")
_CLOCK_RE = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?$")


def _coerce_time(value: Any) -> time | None:
    """Pull a wall-clock time out of whatever the platform sent."""
    if isinstance(value, str):
        text = value.strip()
        if _ISO_RE.match(text):
            try:
                return datetime.fromisoformat(text.replace("Z", "+00:00")).time().replace(
                    second=0, microsecond=0
                )
            except ValueError:
                return None
        if _CLOCK_RE.match(text):
            parts = [int(p) for p in text.split(":")]
            return time(parts[0] % 24, parts[1])
    if isinstance(value, (int, float)) and 0 < value < 4_000_000_000:
        # Unix seconds. Milliseconds would be out of range and are rejected,
        # rather than being silently misread as a date in 1970.
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc).time().replace(
                second=0, microsecond=0
            )
        except (OverflowError, OSError, ValueError):
            return None
    return None


def _looks_like_container(key: str) -> bool:
    lowered = key.lower()
    return any(hint in lowered for hint in SLOT_CONTAINER_HINTS)


def _table_type(node: dict, depth: int = 1) -> str:
    """Find the seating descriptor, which is often nested one level down.

    Resy hangs it off ``config.type``, SevenRooms puts it inline. Descending a
    level covers both without needing to know which platform sent the payload.
    Matters more than it looks: bar seats versus dining tables is exactly the
    distinction a bar search cares about.
    """
    for key, value in node.items():
        lowered = key.lower()
        if isinstance(value, str) and any(h in lowered for h in TABLE_TYPE_HINTS):
            if not _coerce_time(value):
                return value.strip()[:60]
    if depth > 0:
        for value in node.values():
            if isinstance(value, dict):
                nested = _table_type(value, depth - 1)
                if nested:
                    return nested
    return ""


def _find_time(node: dict, depth: int = 1) -> tuple[time | None, str | None]:
    """Find this node's time. Returns (time, key_that_supplied_it).

    Descends one level, because the time and the seating type routinely live in
    different sub-objects of the same slot — Resy puts the time in ``date.start``
    and the type in ``config.type``. The slot node has to be able to claim both,
    or the seating type is lost; the returned key lets the caller avoid
    re-visiting the sub-object and yielding the same slot twice without it.
    """
    for key, value in node.items():
        if isinstance(value, (str, int, float)) and any(
            h in key.lower() for h in TIME_VALUE_HINTS
        ):
            candidate = _coerce_time(value)
            if candidate is not None:
                return candidate, None

    if depth > 0:
        for key, value in node.items():
            if isinstance(value, dict):
                nested, _ = _find_time(value, depth - 1)
                if nested is not None:
                    return nested, key
    return None, None


def _walk(node: Any, in_container: bool) -> Iterator[tuple[time, str, dict]]:
    """Yield (time, table_type, raw_node) for every slot-looking object found."""
    if isinstance(node, dict):
        found_time, consumed_key = _find_time(node)

        # Only accept a time if we are inside something that announced itself as
        # a slot container. Otherwise a venue's "opening_time" or a payload's
        # "generated_at" would be scooped up as bookable inventory.
        if found_time is not None and in_container:
            yield found_time, _table_type(node), node

        for key, value in node.items():
            if key == consumed_key:
                continue
            yield from _walk(value, in_container or _looks_like_container(key))

    elif isinstance(node, list):
        for item in node:
            # A container holding bare times — `{"slot_times": ["18:00", ...]}`.
            # Without this, the simplest possible shape parses to nothing.
            if in_container and isinstance(item, (str, int, float)):
                candidate = _coerce_time(item)
                if candidate is not None:
                    yield candidate, "", {"value": item}
                continue
            yield from _walk(item, in_container)


def extract_slots(payload: Any, party_size: int) -> list[Slot]:
    """Find every bookable time in an arbitrary availability payload.

    Deliberately shape-agnostic — see the module docstring. De-duplicates on
    (time, table_type), because platforms commonly repeat the same slot under
    several seating configurations.
    """
    seen: set[tuple[time, str]] = set()
    slots: list[Slot] = []
    for slot_time, table_type, raw in _walk(payload, in_container=False):
        key = (slot_time, table_type)
        if key in seen:
            continue
        seen.add(key)
        slots.append(
            Slot(slot_time=slot_time, party_size=party_size, table_type=table_type, raw=raw)
        )
    return sorted(slots, key=lambda s: (s.slot_time, s.table_type))


@dataclass
class CommunityAdapter(BaseAdapter):
    """Base for availability adapters.

    Subclasses supply ``build_request`` and inherit politeness, the opt-in gate,
    and the tolerant parser. They must never implement booking: this class
    offers no write path, and adding one is out of scope for the project.
    """

    tier: str = "community"
    source: Source = Source.MANUAL
    name: str = "community"

    def __post_init__(self) -> None:
        if not settings.enable_community_adapters:
            raise NotSupported(
                f"{self.name} is a community adapter and is disabled. "
                "Set BARSCOUT_ENABLE_COMMUNITY_ADAPTERS=true to opt in, "
                "having read the terms-of-service note in "
                "src/barscout/adapters/community/base.py"
            )
        self.client = PoliteClient(headers=self.extra_headers())

    # -- to be provided by subclasses --------------------------------------

    def extra_headers(self) -> dict[str, str]:
        return {}

    def build_request(
        self, source_id: str, service_date: date, party_size: int
    ) -> tuple[str, str, dict]:
        """Return (method, url, kwargs) for the availability call."""
        raise NotSupported(f"{self.name} has no availability request defined")

    # -- shared implementation ---------------------------------------------

    def availability(
        self, source_id: str, service_date: date, party_size: int, **kwargs
    ) -> AvailabilityResult:
        method, url, request_kwargs = self.build_request(source_id, service_date, party_size)
        response = self.client.request(method, url, **request_kwargs)

        if response.status_code == 404:
            # A missing venue is not an empty one. Raising keeps "we don't know"
            # distinct from "nothing available".
            raise LookupError(f"{self.name}: venue {source_id!r} not found (404)")
        response.raise_for_status()

        try:
            payload = response.json()
        except ValueError as exc:
            raise ValueError(
                f"{self.name}: response was not JSON — the endpoint shape has "
                f"probably changed. Run `barscout probe {self.name}` to inspect it."
            ) from exc

        slots = extract_slots(payload, party_size)
        if not slots:
            log.info(
                "%s: no slots parsed for %s on %s. If the venue really is "
                "booked out this is correct; if not, the payload shape has "
                "changed — run `barscout probe %s`.",
                self.name,
                source_id,
                service_date,
                self.name,
            )

        return AvailabilityResult(
            source=self.source,
            service_date=service_date,
            party_size=party_size,
            captured_at=datetime.now(timezone.utc),
            slots=slots,
            raw=payload if isinstance(payload, dict) else {"payload": payload},
        )

    def probe(self, source_id: str, service_date: date, party_size: int) -> dict:
        """Return the raw response plus what the parser made of it.

        The fastest way to correct a drifted shape: see the payload and the
        parse side by side.
        """
        method, url, request_kwargs = self.build_request(source_id, service_date, party_size)
        response = self.client.request(method, url, **request_kwargs)
        try:
            payload = response.json()
        except ValueError:
            payload = {"_non_json_body": response.text[:4000]}
        return {
            "adapter": self.name,
            "request": {"method": method, "url": url, "kwargs": request_kwargs},
            "status": response.status_code,
            "payload": payload,
            "parsed_slots": [
                {"time": s.slot_time.isoformat(), "table_type": s.table_type}
                for s in extract_slots(payload, party_size)
            ],
        }

    def close(self) -> None:
        client = getattr(self, "client", None)
        if client:
            client.close()
