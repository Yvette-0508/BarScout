"""Geo primitives. Small enough to keep dependency-free."""

from __future__ import annotations

import math
from dataclasses import dataclass

EARTH_RADIUS_M = 6_371_000.0


@dataclass(frozen=True)
class LatLng:
    lat: float
    lng: float


@dataclass(frozen=True)
class BBox:
    """Axis-aligned bounding box, south-west to north-east."""

    south: float
    west: float
    north: float
    east: float

    def contains(self, point: LatLng) -> bool:
        return (
            self.south <= point.lat <= self.north and self.west <= point.lng <= self.east
        )

    @property
    def center(self) -> LatLng:
        return LatLng((self.south + self.north) / 2, (self.west + self.east) / 2)

    @property
    def radius_m(self) -> float:
        """Radius of the circle that covers the box — Google's nearby search
        takes a circle, so we inscribe the box in one."""
        corner = LatLng(self.north, self.east)
        return haversine_m(self.center, corner)

    @classmethod
    def from_dict(cls, d: dict) -> BBox:
        return cls(south=d["south"], west=d["west"], north=d["north"], east=d["east"])


def haversine_m(a: LatLng, b: LatLng) -> float:
    """Great-circle distance in metres."""
    phi1, phi2 = math.radians(a.lat), math.radians(b.lat)
    dphi = phi2 - phi1
    dlambda = math.radians(b.lng - a.lng)
    h = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(h))
