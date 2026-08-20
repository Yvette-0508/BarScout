"""Google Places API (New).

Used for two things: geographic discovery (``places:searchNearby``) and
reputation enrichment (``places/{id}``).

Cost note that matters in practice: fields are billed in tiers, and the two we
care about most — ``rating`` and ``userRatingCount`` — sit in the Enterprise SKU.
We therefore (a) request the narrowest possible FieldMask, and (b) cache
reputation for ``reputation_ttl_days``. Ratings move on a scale of months; there
is no reason to pay for them hourly.

Google removed "popular times" from the Places API, so busyness has to come from
elsewhere (see the BestTime adapter).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx

from ...config import settings
from ...geo import BBox
from ...models import ReservationModel, Source
from ..base import BaseAdapter, DiscoveredVenue, Metrics

BASE_URL = "https://places.googleapis.com/v1"

# Keep these lists tight — every field is money.
DISCOVER_FIELDS = ",".join(
    [
        "places.id",
        "places.displayName",
        "places.location",
        "places.formattedAddress",
        "places.primaryType",
        "places.priceLevel",
        "places.rating",
        "places.userRatingCount",
        "places.reservable",
        "places.businessStatus",
    ]
)

DETAIL_FIELDS = ",".join(
    ["id", "displayName", "rating", "userRatingCount", "priceLevel", "reservable"]
)

# Reviews and photos are the expensive tier (Enterprise + Atmosphere), so they
# are a separate call made only when we actually intend to build a profile.
# Worth the cost: without review text there is no style axis and no
# authenticity check, which is two of the four ranking axes dark.
EVIDENCE_FIELDS = ",".join(
    [
        "id",
        "reviews",
        "photos",
        "rating",
        "userRatingCount",
        "editorialSummary",
        "reservable",
    ]
)

# Google's priceLevel is an enum string in the new API.
_PRICE_LEVELS = {
    "PRICE_LEVEL_FREE": 0,
    "PRICE_LEVEL_INEXPENSIVE": 1,
    "PRICE_LEVEL_MODERATE": 2,
    "PRICE_LEVEL_EXPENSIVE": 3,
    "PRICE_LEVEL_VERY_EXPENSIVE": 4,
}

DEFAULT_TYPES = ["bar", "wine_bar", "cocktail_lounge", "pub", "night_club"]


def parse_price_level(value: str | int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    return _PRICE_LEVELS.get(value)


def parse_place(place: dict, source: Source = Source.GOOGLE_PLACES) -> DiscoveredVenue:
    """Translate one Places API object into our dataclass.

    Split out from the HTTP call so it can be tested against recorded fixtures
    without a key (see tests/fixtures/google_places_*.json).
    """
    location = place.get("location") or {}
    reservable = place.get("reservable")

    # `reservable` is a weak hint, not the truth: Google marks plenty of
    # walk-in-only bars as reservable and vice versa. We only use it to seed a
    # guess, and let curated overrides win (see resolve.apply_overrides).
    if reservable is True:
        model = ReservationModel.HYBRID
    elif reservable is False:
        model = ReservationModel.WALKIN_ONLY
    else:
        model = ReservationModel.UNKNOWN

    return DiscoveredVenue(
        source=source,
        source_id=place["id"],
        name=(place.get("displayName") or {}).get("text", "").strip(),
        lat=location.get("latitude", 0.0),
        lng=location.get("longitude", 0.0),
        address=place.get("formattedAddress"),
        category=place.get("primaryType"),
        price_level=parse_price_level(place.get("priceLevel")),
        reservation_model=model,
        rating=place.get("rating"),
        review_count=place.get("userRatingCount"),
        extra={"business_status": place.get("businessStatus")},
    )


@dataclass(slots=True)
class PlaceReview:
    """One review as Google returns it."""

    external_id: str
    rating: float | None
    text: str
    published_at: datetime | None
    author_display_name: str | None
    author_review_count: int | None
    language: str | None


@dataclass(slots=True)
class PlacePhoto:
    """A photo reference. The bytes are a separate, billed request."""

    name: str
    width: int | None
    height: int | None
    author_display_name: str | None
    # Google exposes photo attributions but not whether a shot is professional.
    # We infer that from the image itself in `vision.py`; the attribution is
    # kept only as a weak hint.
    is_venue_attributed: bool = False


@dataclass(slots=True)
class PlaceEvidence:
    source_id: str
    reviews: list[PlaceReview] = field(default_factory=list)
    photos: list[PlacePhoto] = field(default_factory=list)
    editorial_summary: str | None = None
    rating: float | None = None
    review_count: int | None = None


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_evidence(payload: dict) -> PlaceEvidence:
    """Translate a Place Details evidence response.

    Split from the HTTP call so the whole thing is testable from a recorded
    fixture with no key and no billing.
    """
    reviews: list[PlaceReview] = []
    for raw in payload.get("reviews") or []:
        author = raw.get("authorAttribution") or {}
        text_block = raw.get("originalText") or raw.get("text") or {}
        reviews.append(
            PlaceReview(
                # `name` is stable per review; fall back to a content hash so a
                # payload without one still de-duplicates across runs.
                external_id=raw.get("name")
                or f"sha:{hashlib.sha256((text_block.get('text') or '').encode()).hexdigest()[:24]}",
                rating=raw.get("rating"),
                text=(text_block.get("text") or "").strip(),
                published_at=_parse_timestamp(raw.get("publishTime")),
                author_display_name=author.get("displayName"),
                # Google does not expose a reviewer's total review count, so the
                # throwaway-account check cannot run on Places data alone. It
                # stays None rather than being guessed — a fabricated value here
                # would silently corrupt the trust score.
                author_review_count=None,
                language=text_block.get("languageCode"),
            )
        )

    photos: list[PlacePhoto] = []
    for raw in payload.get("photos") or []:
        if not raw.get("name"):
            continue
        attributions = raw.get("authorAttributions") or []
        photos.append(
            PlacePhoto(
                name=raw["name"],
                width=raw.get("widthPx"),
                height=raw.get("heightPx"),
                author_display_name=(attributions[0].get("displayName") if attributions else None),
                is_venue_attributed=any(
                    (a.get("displayName") or "").lower().startswith(("owner", "business"))
                    for a in attributions
                ),
            )
        )

    summary = (payload.get("editorialSummary") or {}).get("text")

    return PlaceEvidence(
        source_id=payload.get("id", ""),
        reviews=reviews,
        photos=photos,
        editorial_summary=summary.strip() if summary else None,
        rating=payload.get("rating"),
        review_count=payload.get("userRatingCount"),
    )


class GooglePlacesAdapter(BaseAdapter):
    name = "google_places"
    source = Source.GOOGLE_PLACES
    tier = "official"

    def __init__(self, api_key: str, client: httpx.Client | None = None) -> None:
        self.api_key = api_key
        self._client = client or httpx.Client(
            timeout=20.0, headers={"User-Agent": settings.user_agent}
        )

    # -- discovery ---------------------------------------------------------

    def discover(
        self,
        bbox: BBox,
        included_types: list[str] | None = None,
        max_results: int = 20,
        **kwargs,
    ) -> list[DiscoveredVenue]:
        """Nearby search over the circle that covers ``bbox``.

        The API caps a single response at 20 places, so a real city sweep tiles
        the bounding box into overlapping circles. Tiling lives in
        ``pipeline.discover`` — this adapter stays a thin wrapper over one call.
        """
        center = bbox.center
        payload = {
            "includedTypes": included_types or DEFAULT_TYPES,
            "maxResultCount": min(max_results, 20),
            "locationRestriction": {
                "circle": {
                    "center": {"latitude": center.lat, "longitude": center.lng},
                    "radius": min(bbox.radius_m, 50_000.0),
                }
            },
        }
        response = self._client.post(
            f"{BASE_URL}/places:searchNearby",
            json=payload,
            headers=self._headers(DISCOVER_FIELDS),
        )
        response.raise_for_status()
        places = response.json().get("places", [])
        return [parse_place(p) for p in places if p.get("id")]

    # -- enrichment --------------------------------------------------------

    def enrich(self, source_id: str, **kwargs) -> Metrics:
        response = self._client.get(
            f"{BASE_URL}/places/{source_id}", headers=self._headers(DETAIL_FIELDS)
        )
        response.raise_for_status()
        return self.parse_metrics(response.json())

    @staticmethod
    def parse_metrics(place: dict) -> Metrics:
        return Metrics(
            source=Source.GOOGLE_PLACES,
            captured_at=datetime.now(timezone.utc),
            rating=place.get("rating"),
            review_count=place.get("userRatingCount"),
            price_level=parse_price_level(place.get("priceLevel")),
            extra={"reservable": place.get("reservable")},
        )

    # -- evidence (reviews, photos, editorial summary) ----------------------

    def evidence(self, source_id: str) -> PlaceEvidence:
        """Fetch review text, photo references and the editorial summary.

        Google returns at most five reviews per place, which is thin for the
        distributional astroturf checks (they need ~25 to say anything) but
        plenty for style extraction — five reviews that discuss the room are
        worth more than five hundred star ratings.
        """
        response = self._client.get(
            f"{BASE_URL}/places/{source_id}", headers=self._headers(EVIDENCE_FIELDS)
        )
        response.raise_for_status()
        return parse_evidence(response.json())

    def photo_bytes(self, photo_name: str, *, max_width: int = 1200) -> bytes:
        """Download one photo.

        ``photo_name`` is the full resource name from the ``photos`` field, e.g.
        ``places/ChIJ.../photos/AeJbb3...``. Google serves a redirect to the
        actual image, so redirects must be followed here.
        """
        response = self._client.get(
            f"{BASE_URL}/{photo_name}/media",
            params={"maxWidthPx": max_width, "skipHttpRedirect": "false"},
            headers={"X-Goog-Api-Key": self.api_key},
            follow_redirects=True,
        )
        response.raise_for_status()
        return response.content

    # -- internals ---------------------------------------------------------

    def _headers(self, field_mask: str) -> dict[str, str]:
        return {
            "X-Goog-Api-Key": self.api_key,
            "X-Goog-FieldMask": field_mask,
            "Content-Type": "application/json",
        }

    def close(self) -> None:
        self._client.close()
