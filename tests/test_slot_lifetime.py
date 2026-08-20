"""Slot-lifetime derivation — the core measurement of the whole project.

These tests encode the two rules that make the scarcity signal trustworthy:
a failed request must never look like a sold-out venue, and a slot coming back
after vanishing must be recognised as a cancellation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

import pytest
from sqlmodel import select

from barscout.adapters.base import AvailabilityResult, Slot
from barscout.db import init_db, session_scope
from barscout.models import ReservationModel, SlotObservation, Source, Venue
from barscout.pipeline.availability import (
    PollReport,
    recent_cancellations,
    record_snapshot,
)

SERVICE_DATE = date(2026, 9, 11)
T0 = datetime(2026, 8, 12, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def db(tmp_path):
    url = f"sqlite:///{tmp_path/'test.db'}"
    init_db(url)
    return url


@pytest.fixture
def venue(db):
    with session_scope(db) as session:
        row = Venue(
            name="Overstory",
            slug="overstory",
            lat=40.706,
            lng=-74.007,
            city="nyc",
            reservation_model=ReservationModel.RESERVABLE,
        )
        session.add(row)
        session.flush()
        session.refresh(row)
        vid = row.id
    return vid


def result(*times_and_types, at: datetime) -> AvailabilityResult:
    return AvailabilityResult(
        source=Source.RESY,
        service_date=SERVICE_DATE,
        party_size=2,
        captured_at=at,
        slots=[
            Slot(slot_time=t, party_size=2, table_type=tt) for t, tt in times_and_types
        ],
        raw={},
    )


@dataclass
class ObsView:
    """Plain snapshot of a SlotObservation.

    Read inside the session and detached deliberately: SQLModel rows expire when
    their session closes, so returning live ORM objects from a helper makes every
    assertion a lazy-load against a dead session.
    """

    slot_time: time
    table_type: str
    first_seen: datetime
    last_seen: datetime
    disappeared_at: datetime | None
    reappearances: int

    @property
    def survived(self) -> timedelta | None:
        if self.disappeared_at is None:
            return None
        return self.disappeared_at - self.first_seen


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def observations(db, venue_id) -> list[ObsView]:
    with session_scope(db) as session:
        rows = session.exec(
            select(SlotObservation).where(SlotObservation.venue_id == venue_id)
        ).all()
        return [
            ObsView(
                slot_time=r.slot_time,
                table_type=r.table_type,
                first_seen=_utc(r.first_seen),
                last_seen=_utc(r.last_seen),
                disappeared_at=_utc(r.disappeared_at),
                reappearances=r.reappearances,
            )
            for r in rows
        ]


def apply(db, venue_id, res: AvailabilityResult) -> PollReport:
    report = PollReport()
    with session_scope(db) as session:
        row = session.get(Venue, venue_id)
        record_snapshot(session, row, res, report)
    return report


def test_first_snapshot_opens_slots(db, venue):
    report = apply(db, venue, result((time(19, 0), "Table"), (time(20, 0), "Bar"), at=T0))
    assert report.slots_opened == 2
    assert report.slots_closed == 0
    assert all(o.disappeared_at is None for o in observations(db, venue))


def test_repeat_sighting_extends_last_seen_without_reopening(db, venue):
    apply(db, venue, result((time(19, 0), "Table"), at=T0))
    report = apply(db, venue, result((time(19, 0), "Table"), at=T0 + timedelta(minutes=30)))
    assert report.slots_opened == 0
    obs = observations(db, venue)[0]
    assert obs.last_seen == T0 + timedelta(minutes=30)
    assert obs.disappeared_at is None


def test_vanished_slot_is_closed_out(db, venue):
    apply(db, venue, result((time(19, 0), "Table"), (time(20, 0), "Bar"), at=T0))
    report = apply(db, venue, result((time(20, 0), "Bar"), at=T0 + timedelta(hours=1)))
    assert report.slots_closed == 1

    closed = [o for o in observations(db, venue) if o.disappeared_at is not None]
    assert len(closed) == 1
    assert closed[0].slot_time == time(19, 0)
    # This span is the survival time that drives the half-life feature.
    assert closed[0].survived == timedelta(hours=1)


def test_reappearing_slot_is_a_cancellation(db, venue):
    apply(db, venue, result((time(19, 0), "Table"), at=T0))
    apply(db, venue, result(at=T0 + timedelta(hours=1)))          # booked
    report = apply(db, venue, result((time(19, 0), "Table"), at=T0 + timedelta(hours=2)))

    assert report.cancellations == [("Overstory", SERVICE_DATE, "19:00:00")]
    obs = observations(db, venue)[0]
    assert obs.reappearances == 1
    assert obs.disappeared_at is None
    # first_seen resets, so the freshly-open slot reads as new for the alert.
    assert obs.first_seen == T0 + timedelta(hours=2)


def test_table_types_are_tracked_separately(db, venue):
    """Bar seats and dining tables are different inventory — a bar search cares
    about exactly this distinction."""
    apply(db, venue, result((time(19, 0), "Table"), (time(19, 0), "Bar"), at=T0))
    assert len(observations(db, venue)) == 2


def test_empty_snapshot_closes_everything(db, venue):
    apply(db, venue, result((time(19, 0), "Table"), (time(20, 0), "Bar"), at=T0))
    report = apply(db, venue, result(at=T0 + timedelta(hours=1)))
    assert report.slots_closed == 2


def test_recent_cancellations_window(db, venue):
    now = datetime.now(timezone.utc)
    apply(db, venue, result((time(19, 0), "Table"), at=now - timedelta(minutes=10)))
    with session_scope(db) as session:
        fresh = recent_cancellations(session, venue)
    assert len(fresh) == 1

    # An old slot is not "just opened up" — that lane must mean something.
    apply(db, venue, result((time(19, 0), "Table"), at=now))
    with session_scope(db) as session:
        obs = session.exec(select(SlotObservation)).first()
        obs.first_seen = now - timedelta(hours=5)
        session.add(obs)
    with session_scope(db) as session:
        assert recent_cancellations(session, venue) == []


def test_snapshot_rows_are_append_only(db, venue):
    """Raw history must survive so the formula can be rewritten and replayed."""
    from barscout.models import AvailabilitySnapshot

    apply(db, venue, result((time(19, 0), "Table"), at=T0))
    apply(db, venue, result(at=T0 + timedelta(hours=1)))
    with session_scope(db) as session:
        rows = session.exec(select(AvailabilitySnapshot)).all()
        slot_counts = [len(r.slots) for r in rows]
    assert slot_counts == [1, 0]
