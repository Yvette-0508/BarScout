"""Curated award lists (50 Best Bars, Michelin, Eater 38, ...).

Cheap to maintain, very high signal-to-noise — and structurally incapable of
telling you what is hot *this weekend*, because it is published once a year.
So awards are used two ways only:

* as a quality gate, letting a venue bypass the review-count threshold, and
* as a cold-start prior, before enough availability history exists to compute
  scarcity.

They are never the primary ranking signal. Ranking on awards means ranking on
who was hot the year the list was compiled.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from ...config import settings
from ...models import ReservationModel, Source
from ..base import BaseAdapter


@dataclass(slots=True)
class AwardRecord:
    list_name: str
    year: int
    rank: int | None
    name: str
    neighborhood: str | None
    reservation_model: ReservationModel
    note: str | None = None


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


def _parse_reservation_model(value: str | None) -> ReservationModel:
    raw = (_clean(value) or "unknown").lower()
    try:
        return ReservationModel(raw)
    except ValueError:
        return ReservationModel.UNKNOWN


def load_award_csv(path: Path) -> list[AwardRecord]:
    """Read one award CSV. Lines starting with ``#`` are comments."""
    records: list[AwardRecord] = []
    with path.open(newline="", encoding="utf-8") as handle:
        lines = [line for line in handle if not line.lstrip().startswith("#")]
    for row in csv.DictReader(lines):
        name = _clean(row.get("name"))
        if not name:
            continue
        rank_raw = _clean(row.get("rank"))
        neighborhood = _clean(row.get("neighborhood"))
        records.append(
            AwardRecord(
                list_name=_clean(row.get("list_name")) or path.stem,
                year=int(row["year"]),
                rank=int(rank_raw) if rank_raw and rank_raw.isdigit() else None,
                name=name,
                neighborhood=None if neighborhood == "unknown" else neighborhood,
                reservation_model=_parse_reservation_model(row.get("reservation_model")),
                note=_clean(row.get("note")),
            )
        )
    return records


class AwardsAdapter(BaseAdapter):
    """Loads every award CSV for a city from ``data/awards/``.

    Requires no credentials, which makes it the source that lets a fresh clone
    produce a ranking on the first run.
    """

    name = "awards"
    source = Source.AWARDS
    tier = "official"

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = Path(data_dir or settings.data_dir) / "awards"

    def load(self, city: str) -> list[AwardRecord]:
        if not self.data_dir.exists():
            return []
        records: list[AwardRecord] = []
        for path in sorted(self.data_dir.glob(f"*_{city}.csv")):
            records.extend(load_award_csv(path))
        return records
