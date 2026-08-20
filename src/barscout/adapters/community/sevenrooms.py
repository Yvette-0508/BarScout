"""SevenRooms availability.

Read the warning in ``base.py`` first — the request shape is unverified. Probe
before trusting it.

SevenRooms is worth supporting early despite being less well known than Resy:
a large share of New York cocktail bars run on it, and unlike Resy its
availability widget is served per-venue, so there is no city-wide index to
crawl. That makes it lighter to poll politely — one request per venue you
actually care about, rather than a sweep.

``source_id`` is the venue's SevenRooms slug, the path segment in its booking
widget URL.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ...models import Source
from .base import CommunityAdapter

BASE_URL = "https://www.sevenrooms.com"
WIDGET_PATH = "/api-yoa/availability/widget/range"


@dataclass
class SevenRoomsAdapter(CommunityAdapter):
    name: str = "sevenrooms"
    source: Source = Source.SEVENROOMS

    def extra_headers(self) -> dict[str, str]:
        return {"Accept": "application/json"}

    def build_request(
        self, source_id: str, service_date: date, party_size: int
    ) -> tuple[str, str, dict]:
        params = {
            "venue": source_id,
            "time_slot": "19:00",
            "party_size": party_size,
            "halo_size_interval": 16,   # widen the window; we filter later
            "start_date": service_date.strftime("%m-%d-%Y"),
            "num_days": 1,
            "channel": "SEVENROOMS_WIDGET",
        }
        return "GET", f"{BASE_URL}{WIDGET_PATH}", {"params": params}
