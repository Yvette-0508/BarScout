"""Tolerant availability parsing.

The adapters call undocumented endpoints whose payload shapes are unverified and
will drift. These tests pin the property that matters: the parser must find times
regardless of nesting, and must never invent them. A wrong parse is worse than an
error here, because "no availability" and "parser broke" look identical
downstream and one of them is a lie.
"""

from __future__ import annotations

from datetime import date, datetime, time, timezone

from barscout.adapters.community.base import extract_slots
from barscout.adapters.official.google_places import parse_evidence

# --- shape tolerance -------------------------------------------------------

RESY_LIKE = {
    "results": {
        "venues": [
            {
                "venue": {"id": {"resy": 1234}, "name": "Overstory"},
                "slots": [
                    {"date": {"start": "2026-09-11 19:00:00"}, "config": {"type": "Table"}},
                    {"date": {"start": "2026-09-11 19:15:00"}, "config": {"type": "Bar"}},
                    {"date": {"start": "2026-09-11 21:30:00"}, "config": {"type": "Table"}},
                ],
            }
        ]
    }
}

SEVENROOMS_LIKE = {
    "data": {
        "availability": {
            "2026-09-11": [
                {
                    "shift_persistent_id": "abc",
                    "times": [
                        {"time_iso": "2026-09-11T18:30:00", "type": "Bar Seats"},
                        {"time_iso": "2026-09-11T20:00:00", "type": "Dining Room"},
                    ],
                }
            ]
        }
    }
}

FLAT_LIKE = {"slot_times": ["18:00", "18:30", "22:15"]}

EPOCH_LIKE = {
    "availableSlots": [
        {"startTime": 1789066800, "tableType": "Counter"},
    ]
}


def times(slots) -> list[time]:
    return [s.slot_time for s in slots]


def test_parses_nested_resy_shape():
    slots = extract_slots(RESY_LIKE, party_size=2)
    assert times(slots) == [time(19, 0), time(19, 15), time(21, 30)]
    assert {s.table_type for s in slots} == {"Table", "Bar"}


def test_parses_nested_sevenrooms_shape():
    slots = extract_slots(SEVENROOMS_LIKE, party_size=2)
    assert times(slots) == [time(18, 30), time(20, 0)]
    assert "Bar Seats" in {s.table_type for s in slots}


def test_parses_flat_list_of_clock_strings():
    assert times(extract_slots(FLAT_LIKE, party_size=2)) == [
        time(18, 0), time(18, 30), time(22, 15)
    ]


def test_parses_epoch_seconds():
    slots = extract_slots(EPOCH_LIKE, party_size=2)
    assert len(slots) == 1
    assert slots[0].table_type == "Counter"


def test_ignores_times_outside_slot_containers():
    """A venue's opening hours or a payload timestamp must not be mistaken for
    bookable inventory — this is the failure that would manufacture availability
    out of nothing."""
    payload = {
        "generated_at": "2026-09-01T12:00:00Z",
        "venue": {"opening_time": "17:00", "closing_time": "02:00"},
        "slots": [{"start": "19:00"}],
    }
    assert times(extract_slots(payload, party_size=2)) == [time(19, 0)]


def test_empty_payload_yields_no_slots():
    assert extract_slots({}, party_size=2) == []
    assert extract_slots({"results": {"venues": []}}, party_size=2) == []


def test_deduplicates_repeated_slots():
    """Platforms commonly repeat the same time under several seating configs."""
    payload = {
        "slots": [
            {"start": "19:00", "type": "Table"},
            {"start": "19:00", "type": "Table"},
            {"start": "19:00", "type": "Bar"},
        ]
    }
    slots = extract_slots(payload, party_size=2)
    assert len(slots) == 2


def test_rejects_millisecond_epoch_rather_than_misreading_it():
    """Milliseconds would silently become a 1970 date; better to drop it."""
    payload = {"slots": [{"startTime": 1789066800000}]}
    assert extract_slots(payload, party_size=2) == []


def test_party_size_is_carried_through():
    slots = extract_slots(FLAT_LIKE, party_size=4)
    assert all(s.party_size == 4 for s in slots)


def test_raw_node_is_retained_for_debugging():
    slots = extract_slots(RESY_LIKE, party_size=2)
    assert slots[0].raw  # the original object, so a drifted shape is inspectable


# --- Google Places evidence -----------------------------------------------


def load_evidence():
    import json
    from pathlib import Path

    path = Path(__file__).parent / "fixtures" / "google_place_evidence.json"
    return parse_evidence(json.loads(path.read_text()))


def test_parses_reviews_with_text_and_dates():
    evidence = load_evidence()
    assert len(evidence.reviews) == 3
    first = evidence.reviews[0]
    assert "terrace view" in first.text
    assert first.rating == 5
    assert first.published_at == datetime(2026, 7, 14, 2, 11, 9, tzinfo=timezone.utc)


def test_handles_both_text_and_originalText_keys():
    evidence = load_evidence()
    assert all(r.text for r in evidence.reviews)


def test_review_without_name_gets_stable_content_id():
    evidence = load_evidence()
    third = evidence.reviews[2]
    assert third.external_id.startswith("sha:")
    # Stable across runs, so re-enriching does not duplicate rows.
    assert load_evidence().reviews[2].external_id == third.external_id


def test_author_review_count_is_none_not_guessed():
    """Google does not expose a reviewer's history. Fabricating a value here
    would silently corrupt the throwaway-account check."""
    evidence = load_evidence()
    assert all(r.author_review_count is None for r in evidence.reviews)


def test_parses_photos_and_flags_owner_attribution():
    evidence = load_evidence()
    # The nameless third photo is dropped; a photo without a reference cannot be
    # fetched later.
    assert len(evidence.photos) == 2
    assert evidence.photos[0].is_venue_attributed is True
    assert evidence.photos[1].is_venue_attributed is False


def test_parses_editorial_summary():
    assert "Art Deco" in load_evidence().editorial_summary


def test_missing_sections_do_not_raise():
    evidence = parse_evidence({"id": "x"})
    assert evidence.reviews == [] and evidence.photos == []
    assert evidence.editorial_summary is None


def test_bad_timestamp_becomes_none():
    evidence = parse_evidence(
        {"id": "x", "reviews": [{"publishTime": "not-a-date", "text": {"text": "hi"}}]}
    )
    assert evidence.reviews[0].published_at is None
