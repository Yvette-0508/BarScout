"""Scarcity — how hard a venue is to actually get into.

The load-bearing signal of the whole project, and the only one that cannot be
bought: manufacturing it means making real bookings you then fail to use, which
costs money and loses the venue covers. Everything else on the board can be
purchased for a few hundred dollars.

Four features, computed over a trailing window and restricted to the city's
prime window — a bar with tables free on a Tuesday at 5pm has told you nothing.

``fill_rate``
    How full the prime window runs, relative to the venue's own baseline.
``slot_half_life``
    How long a slot survives once it appears. The purest demand measure here.
``lead_time``
    How many days ahead the prime window hits zero.
``drop_absorption``
    Share of inventory gone within minutes of a known release time. Sharpest of
    the four, and available nowhere in any public API — it exists only because
    we sample around the drop times in ``cities/*.yaml``.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from ..weights import Weights


@dataclass(slots=True)
class SlotLife:
    """One observed slot and how long it lasted."""

    service_date: date
    slot_time: time
    first_seen: datetime
    last_seen: datetime
    disappeared_at: datetime | None = None
    party_size: int = 2

    @property
    def survived_seconds(self) -> float | None:
        """``None`` while the slot is still open — it has not been taken yet, so
        including it would bias half-life upward on exactly the venues we most
        want to measure."""
        if self.disappeared_at is None:
            return None
        return max(0.0, (self.disappeared_at - self.first_seen).total_seconds())


@dataclass(slots=True)
class ScarcityInput:
    slots: list[SlotLife] = field(default_factory=list)
    # Open vs total prime-window slots per service date, from raw snapshots.
    prime_open_by_date: dict[date, int] = field(default_factory=dict)
    prime_total_by_date: dict[date, int] = field(default_factory=dict)
    # Days of lead time at which each service date first hit zero availability.
    zero_lead_days: list[int] = field(default_factory=list)
    # (slots at release, slots remaining N minutes later) per observed drop.
    drop_observations: list[tuple[int, int]] = field(default_factory=list)
    capacity_seats: int | None = None
    history_days: int = 0


@dataclass(slots=True)
class ScarcityResult:
    score: float | None
    features: dict[str, float] = field(default_factory=dict)
    available: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    mode: str = "cold"

    def explain(self) -> str:
        if self.score is None:
            return "no booking history yet"
        parts = [f"{k}={v:.2f}" for k, v in sorted(self.features.items()) if not k.startswith("_")]
        return ", ".join(parts)


def fill_rate(data: ScarcityInput) -> float | None:
    """1 − (open / total) across observed prime windows."""
    dates = set(data.prime_total_by_date) & set(data.prime_open_by_date)
    if not dates:
        return None
    ratios = []
    for d in dates:
        total = data.prime_total_by_date[d]
        if total <= 0:
            continue
        ratios.append(1.0 - min(1.0, data.prime_open_by_date[d] / total))
    return statistics.fmean(ratios) if ratios else None


def slot_half_life(data: ScarcityInput) -> float | None:
    """Median slot survival, inverted onto 0..1 where 1 = vanishes instantly.

    Median rather than mean: a handful of slots that sit open for weeks would
    otherwise drag the average and hide a venue whose prime slots go in minutes.
    """
    lifetimes = [s.survived_seconds for s in data.slots]
    observed = [t for t in lifetimes if t is not None]
    if len(observed) < 5:
        return None
    median_minutes = statistics.median(observed) / 60.0
    # 10 minutes -> ~0.85, 6 hours -> ~0.35, 3 days -> ~0.05.
    return 1.0 / (1.0 + math.log1p(max(median_minutes, 0.5)) / 2.2)


def lead_time(data: ScarcityInput, *, horizon_days: int = 30) -> float | None:
    """How far ahead the venue books out, normalised by the booking horizon."""
    if not data.zero_lead_days:
        return None
    typical = statistics.median(data.zero_lead_days)
    return min(1.0, max(0.0, typical / horizon_days))


def drop_absorption(data: ScarcityInput) -> float | None:
    """Fraction of released inventory absorbed shortly after a drop."""
    usable = [(at_drop, left) for at_drop, left in data.drop_observations if at_drop > 0]
    if not usable:
        return None
    absorbed = [1.0 - min(1.0, left / at_drop) for at_drop, left in usable]
    return statistics.fmean(absorbed)


def capacity_factor(capacity_seats: int | None) -> float:
    """Correction for venue size.

    Without it, "hardest to book" collapses into "smallest room": a twelve-seat
    counter sells out structurally, every night, forever. The signal we want is
    demand relative to supply, so small venues are damped and large ones
    amplified. A 200-seat room that sells out is genuinely remarkable; a
    12-seater doing the same is Tuesday.
    """
    if not capacity_seats or capacity_seats <= 0:
        return 1.0
    # Log-scaled around a ~60-seat reference bar, clamped to avoid extremes.
    return max(0.6, min(1.4, 1.0 + 0.22 * math.log(capacity_seats / 60.0)))


def compute(data: ScarcityInput, weights: Weights) -> ScarcityResult:
    """Weighted blend of whatever features have enough evidence.

    Weights are renormalised over the available features, so a venue with only
    fill-rate history still gets a usable score instead of an artificially low
    one — missing data must not read as "easy to book".
    """
    raw: dict[str, float | None] = {
        "fill_rate": fill_rate(data),
        "slot_half_life": slot_half_life(data),
        "lead_time": lead_time(data),
        "drop_absorption": drop_absorption(data),
    }
    present = {k: v for k, v in raw.items() if v is not None}
    missing = [k for k, v in raw.items() if v is None]

    warming_after = weights.i("cold_start.warming_after_days", 7)
    full_after = weights.i("cold_start.full_after_days", 28)
    if data.history_days >= full_after:
        mode = "full"
    elif data.history_days >= warming_after:
        mode = "warming"
    else:
        mode = "cold"

    if not present:
        return ScarcityResult(None, {}, [], missing, mode)

    configured = weights.normalized(
        "scarcity",
        {
            "fill_rate": 0.30,
            "slot_half_life": 0.28,
            "lead_time": 0.22,
            "drop_absorption": 0.20,
        },
    )
    subset = {k: configured.get(k, 0.0) for k in present}
    total = sum(subset.values()) or 1e-9
    score = sum(present[k] * subset[k] for k in present) / total

    features = {k: round(v, 4) for k, v in present.items()}

    if weights.b("scarcity.capacity_normalize", True):
        factor = capacity_factor(data.capacity_seats)
        score = min(1.0, score * factor)
        features["_capacity_factor"] = round(factor, 3)

    # Confidence ramp: a venue with four days of history should not sit beside
    # one with four months as though the numbers were equally earned.
    if mode == "cold":
        score *= 0.5
    elif mode == "warming":
        score *= 0.8
    features["_history_days"] = float(data.history_days)

    return ScarcityResult(
        score=round(min(1.0, max(0.0, score)), 4),
        features=features,
        available=sorted(present),
        missing=missing,
        mode=mode,
    )


def prime_window_dates(
    *, weekdays: tuple[int, ...], start: date, days: int
) -> list[date]:
    """Service dates in the next ``days`` that fall on prime weekdays."""
    return [
        start + timedelta(days=i)
        for i in range(days)
        if (start + timedelta(days=i)).weekday() in weekdays
    ]
