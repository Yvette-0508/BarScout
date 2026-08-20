"""Availability polling and slot-lifetime derivation.

This is the module the whole project exists for. Everything else measures
things you could look up; this measures how fast tables disappear, which nobody
publishes.

Two responsibilities:

**Snapshot** — record what a platform showed us, append-only, raw payload
included. Never mutated, so the scoring formula can be rewritten and replayed
over the same history.

**Derive** — fold consecutive snapshots into slot lifetimes. A slot's
``first_seen`` to ``disappeared_at`` span is the survival time that drives the
half-life feature, and a slot that *reappears* after vanishing is a cancellation
— the single most useful event this system can detect for a user.

The derivation is where the subtlety lives. A slot missing from the current
snapshot means one of two things: it was taken, or the request failed. Treating
a failed request as "everything got booked" would manufacture enormous fake
scarcity, so a snapshot that errored is never used to close out slots.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

from sqlmodel import select

from ..adapters import available_adapters
from ..adapters.base import AvailabilityResult
from ..cities import City
from ..db import init_db, session_scope
from ..models import AvailabilitySnapshot, ReservationModel, SlotObservation, Source, Venue

log = logging.getLogger(__name__)

# How recently a slot must have appeared to count as "just opened up".
CANCELLATION_WINDOW = timedelta(hours=1)


@dataclass
class PollReport:
    venues_polled: int = 0
    snapshots_written: int = 0
    slots_seen: int = 0
    slots_opened: int = 0
    slots_closed: int = 0
    cancellations: list[tuple[str, date, str]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{self.venues_polled} venues polled | {self.snapshots_written} snapshots | "
            f"{self.slots_opened} slots opened, {self.slots_closed} closed"
        )


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def record_snapshot(
    session, venue: Venue, result: AvailabilityResult, report: PollReport
) -> None:
    """Persist the raw snapshot and update derived slot lifetimes."""
    session.add(
        AvailabilitySnapshot(
            venue_id=venue.id,
            source=result.source,
            captured_at=result.captured_at,
            service_date=result.service_date,
            party_size=result.party_size,
            slots=[
                {
                    "time": s.slot_time.isoformat(),
                    "table_type": s.table_type,
                    "party_size": s.party_size,
                }
                for s in result.slots
            ],
            raw=result.raw,
        )
    )
    report.snapshots_written += 1
    report.slots_seen += len(result.slots)

    existing = {
        (obs.slot_time, obs.table_type): obs
        for obs in session.exec(
            select(SlotObservation).where(
                SlotObservation.venue_id == venue.id,
                SlotObservation.service_date == result.service_date,
                SlotObservation.party_size == result.party_size,
                SlotObservation.source == result.source,
            )
        ).all()
    }

    seen_now: set[tuple] = set()
    for slot in result.slots:
        key = (slot.slot_time, slot.table_type)
        seen_now.add(key)
        obs = existing.get(key)

        if obs is None:
            session.add(
                SlotObservation(
                    venue_id=venue.id,
                    source=result.source,
                    service_date=result.service_date,
                    slot_time=slot.slot_time,
                    party_size=result.party_size,
                    table_type=slot.table_type,
                    first_seen=result.captured_at,
                    last_seen=result.captured_at,
                )
            )
            report.slots_opened += 1
            continue

        if obs.disappeared_at is not None:
            # Gone and back again: somebody cancelled. This is the event worth
            # alerting on, and the reason `reappearances` is tracked at all.
            obs.reappearances += 1
            obs.disappeared_at = None
            obs.first_seen = result.captured_at
            report.cancellations.append(
                (venue.name, result.service_date, slot.slot_time.isoformat())
            )
        obs.last_seen = result.captured_at
        session.add(obs)

    # Close out anything that vanished. Safe here because we only reach this
    # point on a successful response — a failed request never closes slots.
    for key, obs in existing.items():
        if key in seen_now or obs.disappeared_at is not None:
            continue
        obs.disappeared_at = result.captured_at
        session.add(obs)
        report.slots_closed += 1


def poll_city(
    city: City,
    *,
    adapter_names: list[str] | None = None,
    horizon_days: int = 30,
    party_size: int | None = None,
    prime_only: bool = True,
    limit: int | None = None,
) -> PollReport:
    """Poll availability for a city's bookable venues.

    Only prime-window dates by default. Polling every night of the month for
    every venue multiplies request volume by ~30 for signal that adds little:
    scarcity is a property of prime time.
    """
    init_db()
    report = PollReport()

    adapters = {
        name: adapter
        for name, adapter in available_adapters().items()
        if getattr(adapter, "tier", "official") in ("community", "vendor")
        and (adapter_names is None or name in adapter_names)
    }
    if not adapters:
        report.errors.append(
            (
                "config",
                "No availability adapter enabled. Set "
                "BARSCOUT_ENABLE_COMMUNITY_ADAPTERS=true (and read the ToS note) "
                "or configure a vendor adapter.",
            )
        )
        return report

    party = party_size or city.reference_party_size
    today = date.today()
    if prime_only:
        service_dates = [
            today + timedelta(days=i)
            for i in range(1, horizon_days + 1)
            if (today + timedelta(days=i)).weekday() in city.prime_window.weekdays
        ]
    else:
        service_dates = [today + timedelta(days=i) for i in range(1, horizon_days + 1)]

    with session_scope() as session:
        venues = session.exec(
            select(Venue).where(Venue.city == city.key, Venue.active == True)  # noqa: E712
        ).all()
        if limit:
            venues = venues[:limit]

        for venue in venues:
            if venue.reservation_model is ReservationModel.WALKIN_ONLY:
                # Not a failure: this venue will never have inventory. Polling it
                # would be a request that can only ever return nothing.
                report.skipped.append((venue.name, "walk-in only"))
                continue

            polled_any = False
            for name, adapter in adapters.items():
                source_id = venue.source_ids.get(getattr(adapter, "source", Source.MANUAL).value)
                if not source_id:
                    continue
                polled_any = True
                for service_date in service_dates:
                    try:
                        result = adapter.availability(source_id, service_date, party)
                    except LookupError as exc:
                        report.errors.append((venue.name, str(exc)))
                        break
                    except Exception as exc:  # noqa: BLE001
                        report.errors.append((venue.name, f"{name} {service_date}: {exc}"))
                        continue
                    record_snapshot(session, venue, result, report)

            if polled_any:
                report.venues_polled += 1
            else:
                report.skipped.append(
                    (venue.name, "no platform id — add one to venue.source_ids")
                )

    return report


def load_scarcity_input(session, venue: Venue, city: City):
    """Assemble the scarcity feature input from stored observations.

    Bridges the raw history into :mod:`barscout.scoring.scarcity`, which is kept
    pure so the formula can be tested without a database.
    """
    from ..scoring.scarcity import ScarcityInput, SlotLife

    observations = session.exec(
        select(SlotObservation).where(SlotObservation.venue_id == venue.id)
    ).all()
    snapshots = session.exec(
        select(AvailabilitySnapshot).where(AvailabilitySnapshot.venue_id == venue.id)
    ).all()

    prime = city.prime_window
    prime_obs = [
        obs
        for obs in observations
        if obs.service_date.weekday() in prime.weekdays
        and prime.start <= obs.slot_time <= prime.end
    ]

    slots = [
        SlotLife(
            service_date=obs.service_date,
            slot_time=obs.slot_time,
            first_seen=_aware(obs.first_seen),
            last_seen=_aware(obs.last_seen),
            disappeared_at=_aware(obs.disappeared_at) if obs.disappeared_at else None,
            party_size=obs.party_size,
        )
        for obs in prime_obs
    ]

    # Open vs total per service date, taken from the most recent snapshot for
    # each date. "Total" uses the peak ever observed for that date as the
    # capacity baseline, since a platform only ever shows what is still free.
    open_by_date: dict[date, int] = {}
    peak_by_date: dict[date, int] = {}
    latest_capture: dict[date, datetime] = {}

    for snap in snapshots:
        in_prime = [
            s
            for s in snap.slots
            if _slot_in_prime(s.get("time"), prime)
        ]
        count = len(in_prime)
        peak_by_date[snap.service_date] = max(peak_by_date.get(snap.service_date, 0), count)
        captured = _aware(snap.captured_at)
        if captured >= latest_capture.get(snap.service_date, captured - timedelta(days=1)):
            latest_capture[snap.service_date] = captured
            open_by_date[snap.service_date] = count

    history_days = 0
    if snapshots:
        earliest = min(_aware(s.captured_at) for s in snapshots)
        history_days = (datetime.now(timezone.utc) - earliest).days

    zero_lead: list[int] = [
        (service_date - latest_capture[service_date].date()).days
        for service_date, count in open_by_date.items()
        if count == 0 and service_date in latest_capture
    ]

    return ScarcityInput(
        slots=slots,
        prime_open_by_date=open_by_date,
        prime_total_by_date={d: v for d, v in peak_by_date.items() if v > 0},
        zero_lead_days=[d for d in zero_lead if d >= 0],
        drop_observations=[],  # populated by the drop-time sampler, Phase 2
        capacity_seats=venue.capacity_seats,
        history_days=history_days,
    )


def _slot_in_prime(time_str: str | None, prime) -> bool:
    if not time_str:
        return False
    try:
        hour, minute = (int(p) for p in time_str.split(":")[:2])
    except ValueError:
        return False
    from datetime import time as _time

    return prime.start <= _time(hour, minute) <= prime.end


def recent_cancellations(
    session, venue_id: int, *, within: timedelta = CANCELLATION_WINDOW
) -> list[SlotObservation]:
    """Slots that opened up in the last hour at this venue.

    Drives the ``just_opened`` lane. A slot appearing at a venue that is
    normally booked out is the highest-value result the system produces.
    """
    cutoff = datetime.now(timezone.utc) - within
    observations = session.exec(
        select(SlotObservation).where(
            SlotObservation.venue_id == venue_id,
            SlotObservation.disappeared_at == None,  # noqa: E711
        )
    ).all()
    return [obs for obs in observations if _aware(obs.first_seen) >= cutoff]
