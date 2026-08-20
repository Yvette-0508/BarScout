"""City configuration loader."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from pathlib import Path

import yaml

from .config import settings
from .geo import BBox


@dataclass(frozen=True)
class DropTime:
    """A known reservation release moment.

    Sampling densely around these is what makes ``drop_absorption`` measurable:
    the fraction of a venue's inventory that vanishes within minutes of release
    is the sharpest demand signal available, and it exists nowhere in any public
    API.
    """

    platform: str
    local_time: time
    lead_days: int


@dataclass(frozen=True)
class Neighborhood:
    key: str
    display_name: str
    bbox: BBox


@dataclass(frozen=True)
class PrimeWindow:
    weekdays: tuple[int, ...]
    start: time
    end: time

    def covers(self, weekday: int, at: time) -> bool:
        return weekday in self.weekdays and self.start <= at <= self.end


@dataclass(frozen=True)
class City:
    key: str
    display_name: str
    timezone: str
    prime_window: PrimeWindow
    reference_party_size: int
    drop_times: tuple[DropTime, ...]
    neighborhoods: dict[str, Neighborhood]

    def bbox(self, neighborhood: str | None = None) -> BBox:
        if neighborhood:
            try:
                return self.neighborhoods[neighborhood].bbox
            except KeyError:
                known = ", ".join(sorted(self.neighborhoods))
                raise KeyError(f"Unknown neighborhood '{neighborhood}'. Known: {known}") from None
        return self.envelope()

    def envelope(self) -> BBox:
        boxes = [n.bbox for n in self.neighborhoods.values()]
        return BBox(
            south=min(b.south for b in boxes),
            west=min(b.west for b in boxes),
            north=max(b.north for b in boxes),
            east=max(b.east for b in boxes),
        )


def _parse_time(value: str) -> time:
    hour, minute = (int(part) for part in value.split(":")[:2])
    return time(hour, minute)


def load_city(key: str, cities_dir: Path | None = None) -> City:
    directory = cities_dir or settings.cities_dir
    path = Path(directory) / f"{key}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No city config at {path}")
    raw = yaml.safe_load(path.read_text())

    window = raw["prime_window"]
    neighborhoods = {
        nkey: Neighborhood(
            key=nkey,
            display_name=value.get("display_name", nkey),
            bbox=BBox.from_dict(value["bbox"]),
        )
        for nkey, value in raw.get("neighborhoods", {}).items()
    }

    return City(
        key=raw["city"],
        display_name=raw.get("display_name", raw["city"]),
        timezone=raw.get("timezone", "UTC"),
        prime_window=PrimeWindow(
            weekdays=tuple(window["weekdays"]),
            start=_parse_time(window["start"]),
            end=_parse_time(window["end"]),
        ),
        reference_party_size=raw.get("reference_party_size", 2),
        drop_times=tuple(
            DropTime(
                platform=d["platform"],
                local_time=_parse_time(d["local_time"]),
                lead_days=d["lead_days"],
            )
            for d in raw.get("drop_times", [])
        ),
        neighborhoods=neighborhoods,
    )
