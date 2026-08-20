"""Adapter registry.

Official adapters register themselves when a credential is available. Community
adapters register only when the user has explicitly opted in, and the first time
that happens we print a notice — an opt-in nobody noticed is not an opt-in.
"""

from __future__ import annotations

import logging

from ..config import settings
from .base import (
    Adapter,
    AvailabilityResult,
    BaseAdapter,
    DiscoveredVenue,
    Metrics,
    NotSupported,
    Slot,
)

log = logging.getLogger(__name__)

__all__ = [
    "Adapter",
    "AvailabilityResult",
    "BaseAdapter",
    "DiscoveredVenue",
    "Metrics",
    "NotSupported",
    "Slot",
    "available_adapters",
    "get_adapter",
]

_COMMUNITY_NOTICE = """
BarScout: community adapters are ENABLED.

These adapters call endpoints that reservation platforms use internally but do
not publish. Automated access generally violates their Terms of Service, and
they may rate-limit or block you. You have opted in; the risk is yours.

BarScout is a read-only observer. It does not book, hold, or cancel
reservations, and pull requests adding that capability will be declined —
reservation sniping is what turns a useful tool into a burden for the
restaurants it depends on.
""".strip()

_notice_shown = False


def _build_official() -> dict[str, Adapter]:
    from .official.awards import AwardsAdapter
    from .official.google_places import GooglePlacesAdapter

    adapters: dict[str, Adapter] = {"awards": AwardsAdapter()}
    if settings.google_places_key:
        adapters["google_places"] = GooglePlacesAdapter(settings.google_places_key)
    return adapters


def _build_community() -> dict[str, Adapter]:
    global _notice_shown
    if not settings.enable_community_adapters:
        return {}
    if not _notice_shown:
        print(_COMMUNITY_NOTICE)
        _notice_shown = True

    from .community.opentable import OpenTableAdapter
    from .community.resy import ResyAdapter
    from .community.sevenrooms import SevenRoomsAdapter

    adapters: dict[str, Adapter] = {}
    for name, factory in (
        ("resy", ResyAdapter),
        ("sevenrooms", SevenRoomsAdapter),
        ("opentable", OpenTableAdapter),
    ):
        try:
            adapters[name] = factory()
        except NotSupported as exc:
            log.debug("Community adapter %s unavailable: %s", name, exc)
    return adapters


def available_adapters(include_community: bool | None = None) -> dict[str, Adapter]:
    adapters = _build_official()
    allow = settings.enable_community_adapters if include_community is None else include_community
    if allow:
        adapters.update(_build_community())
    return adapters


def get_adapter(name: str) -> Adapter:
    adapters = available_adapters()
    if name not in adapters:
        known = ", ".join(sorted(adapters)) or "(none configured)"
        raise KeyError(f"No adapter '{name}'. Available: {known}")
    return adapters[name]
