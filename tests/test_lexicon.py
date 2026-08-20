"""Lexicon loading and multilingual query parsing.

The point of these tests is that language lives in data. If a cue word can only
be fixed by editing Python, the split has failed — so the test *inputs* live in
``fixtures/query_cases.yaml`` for the same reason the vocabulary lives in
``locales/``, and this module stays ASCII.
"""

from __future__ import annotations

from datetime import date, time
from pathlib import Path

import pytest
import yaml

from barscout.cities import load_city
from barscout.lexicon import available_locales, build_lexicon, get_lexicon
from barscout.query import (
    parse_party_size,
    parse_price_max,
    parse_query,
    parse_tags,
    parse_time_window,
    parse_vibe_by_cues,
)

CITY = load_city("nyc")
THURSDAY = date(2026, 8, 20)
FIXTURES = yaml.safe_load((Path(__file__).parent / "fixtures" / "query_cases.yaml").read_text())


@pytest.fixture
def lex():
    return get_lexicon(("en", "zh"))


def test_locale_files_are_discoverable():
    assert {"en", "zh"} <= set(available_locales())


def test_english_only_lexicon_ignores_other_locales():
    english = build_lexicon(("en",))
    low, high = english.axis_hits("very quiet spot", "energy")
    assert low > 0 and high == 0


def test_missing_locale_degrades_quietly():
    """A typo'd locale name must warn, not crash the whole search."""
    lexicon = build_lexicon(("en", "klingon"))
    assert lexicon.axis_cues  # English still loaded


# --- parametrised query cases ---------------------------------------------


@pytest.mark.parametrize("case", FIXTURES["cases"], ids=lambda c: c["id"])
def test_query_cases(case):
    intent = parse_query(case["query"], CITY, today=THURSDAY, use_llm=False)
    expect = case["expect"]

    if "neighborhoods" in expect:
        assert intent.neighborhoods == expect["neighborhoods"]
    if "party_size" in expect:
        assert intent.party_size == expect["party_size"]
    if "price_max" in expect:
        assert intent.price_max == expect["price_max"]
    if "require_availability" in expect:
        assert intent.require_availability is expect["require_availability"]
    if "tags_include" in expect:
        assert set(expect["tags_include"]) <= intent.vibe.tags

    if "service_date" in expect:
        assert intent.window is not None, "expected a resolved date"
        assert intent.window.service_date == date.fromisoformat(expect["service_date"])
    if "start" in expect:
        assert intent.window.start == time.fromisoformat(expect["start"])
    if "end" in expect:
        assert intent.window.end == time.fromisoformat(expect["end"])

    for axis, ceiling in (expect.get("axes_below") or {}).items():
        assert axis in intent.vibe.axes, f"axis {axis} not detected"
        assert intent.vibe.axes[axis] < ceiling
    for axis, floor in (expect.get("axes_above") or {}).items():
        assert axis in intent.vibe.axes, f"axis {axis} not detected"
        assert intent.vibe.axes[axis] > floor


@pytest.mark.parametrize("text,expected", list(FIXTURES["party_sizes"].items()))
def test_party_size_phrasings(text, expected, lex):
    assert parse_party_size(text, lex) == expected


@pytest.mark.parametrize("case", FIXTURES["boundary_cases"], ids=lambda c: c["text"][:24])
def test_word_boundary_matching(case, lex):
    """Without boundary matching, 'new' matches 'newest' and 'sat' matches
    'saturate' — the classic substring-matching bug."""
    lowered = case["text"].lower()
    if "axis" in case:
        _, high = lex.axis_hits(lowered, case["axis"])
        assert high == case["high_hits"]
    if "weekday" in case:
        assert lex.weekday(lowered) == case["weekday"]


# --- matching modes --------------------------------------------------------


def test_non_delimited_locale_uses_substring_matching(lex):
    """Languages without word delimiters cannot use word-boundary regex."""
    zh_only = build_lexicon(("zh",))
    assert any(cue.substring for pole in zh_only.axis_cues.values() for cue in pole["low"])
    en_only = build_lexicon(("en",))
    assert not any(cue.substring for pole in en_only.axis_cues.values() for cue in pole["low"])


def test_longer_cues_are_matched_first(lex):
    """'japanese whisky' must win over bare 'whisky'."""
    assert "japanese_whisky" in parse_tags("looking for a japanese whisky bar", lex)


# --- locale-supplied regex fragments ---------------------------------------


def test_range_separators_come_from_locales(lex):
    window = parse_time_window(
        "friday 7-9", today=THURSDAY, default_start=time(18), default_end=time(21), lexicon=lex
    )
    assert window.start == time(19) and window.end == time(21)


def test_am_marker_suppresses_evening_assumption(lex):
    evening = parse_time_window(
        "friday at 9", today=THURSDAY, default_start=time(18), default_end=time(21), lexicon=lex
    )
    morning = parse_time_window(
        "friday at 9am", today=THURSDAY, default_start=time(18), default_end=time(21), lexicon=lex
    )
    assert evening.start == time(21)
    assert morning.start == time(9)


def test_bare_number_without_a_clock_marker_is_not_a_time(lex):
    """Otherwise "9 people" and "$9 cocktails" become 9pm."""
    window = parse_time_window(
        "friday, 9 people",
        today=THURSDAY,
        default_start=time(18),
        default_end=time(21),
        lexicon=lex,
    )
    assert window.start == time(18)  # fell back to the default window


def test_undated_query_returns_no_window(lex):
    """Conservative by design: guessing tonight would be worse than admitting we
    do not know which night they mean."""
    intent = parse_query("somewhere quiet", CITY, today=THURSDAY, use_llm=False)
    assert intent.window is None


def test_price_markers_are_multilingual(lex):
    assert parse_price_max("somewhere cheap", lex) == 2
    assert parse_price_max("$$$", lex) == 3


def test_contradictory_cues_produce_low_emphasis_middle(lex):
    """'lively but we can still talk' should not silently pick a side."""
    vector = parse_vibe_by_cues("lively but quiet enough to talk", lex)
    assert vector.axes["energy"] == 0.5
    assert vector.confidence["energy"] < 0.5


def test_repeated_cues_raise_emphasis(lex):
    single = parse_vibe_by_cues("quiet bar", lex)
    insistent = parse_vibe_by_cues("quiet calm mellow low key spot", lex)
    assert insistent.confidence["energy"] > single.confidence["energy"]


def test_sentence_terminators_merge_across_locales(lex):
    from barscout.profiling import sentence_split

    assert len(sentence_split("Great bar. Loud though.", lex)) == 2
