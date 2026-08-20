"""Resy availability.

Read the warning in ``base.py`` first. The request shape here is a best-effort
reconstruction and has not been verified against a live response — check it with
``barscout probe resy`` before trusting the output.

Resy matters more than the other platforms for this project because its
inventory releases at fixed times (30/28/21 days ahead, on the hour — see
``cities/*.yaml``). Sampling either side of those moments is what makes
``drop_absorption`` measurable, and that feature is the sharpest demand signal
in the system precisely because it exists in no public API.

Authentication: Resy's web client sends a static API key in an ``Authorization``
header. Supply your own via ``BARSCOUT_RESY_API_KEY``; none ships here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ...config import settings
from ...models import Source
from .base import CommunityAdapter

BASE_URL = "https://api.resy.com"
FIND_PATH = "/4/find"


@dataclass
class ResyAdapter(CommunityAdapter):
    name: str = "resy"
    source: Source = Source.RESY

    def extra_headers(self) -> dict[str, str]:
        key = settings.resy_api_key
        headers = {"Accept": "application/json", "X-Origin": "https://resy.com"}
        if key:
            # Resy's client uses a bare API-key scheme rather than a bearer
            # token. Format is `ResyAPI api_key="..."` in the deployments seen
            # publicly; probe to confirm before relying on it.
            headers["Authorization"] = f'ResyAPI api_key="{key}"'
        return headers

    def build_request(
        self, source_id: str, service_date: date, party_size: int
    ) -> tuple[str, str, dict]:
        params = {
            "lat": 0,
            "long": 0,
            "day": service_date.isoformat(),
            "party_size": party_size,
            "venue_id": source_id,
        }
        return "GET", f"{BASE_URL}{FIND_PATH}", {"params": params}
