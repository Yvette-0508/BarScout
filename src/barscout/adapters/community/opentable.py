"""OpenTable availability.

Read the warning in ``base.py`` first, and note an additional caveat specific to
OpenTable: it has **no public API at all**, and availability is gated behind
signed booking-partner agreements. There is no self-serve path to this data, and
its web client is more actively defended than the others — expect this adapter
to be the first to break and the most likely to get you blocked.

If you need OpenTable inventory for anything beyond personal use, the honest
routes are a partner application, or a paid third-party provider that has taken
on the terms itself (see ``adapters/vendor/``). This module exists for
completeness, not as a recommendation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ...models import Source
from .base import CommunityAdapter

BASE_URL = "https://www.opentable.com"
AVAILABILITY_PATH = "/dapi/fe/gql"


@dataclass
class OpenTableAdapter(CommunityAdapter):
    name: str = "opentable"
    source: Source = Source.OPENTABLE

    def extra_headers(self) -> dict[str, str]:
        return {"Accept": "application/json", "Content-Type": "application/json"}

    def build_request(
        self, source_id: str, service_date: date, party_size: int
    ) -> tuple[str, str, dict]:
        # OpenTable's front end speaks GraphQL and the operation name and hash
        # change between deploys, so this will need probing more often than the
        # others.
        body = {
            "operationName": "RestaurantsAvailability",
            "variables": {
                "restaurantIds": [int(source_id)] if source_id.isdigit() else [source_id],
                "date": service_date.isoformat(),
                "time": "19:00",
                "partySize": party_size,
            },
            "query": (
                "query RestaurantsAvailability($restaurantIds:[Int!]!,$date:String!,"
                "$time:String!,$partySize:Int!){availability(restaurantIds:$restaurantIds,"
                "date:$date,time:$time,partySize:$partySize){restaurantId "
                "slots{timeOffsetMinutes dateTime tableType}}}"
            ),
        }
        return "POST", f"{BASE_URL}{AVAILABILITY_PATH}", {"json": body}
