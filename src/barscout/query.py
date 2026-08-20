"""Natural-language query -> structured search intent.

The entry point is a sentence like:

    "quiet japanese whisky bar in the west village, friday around 8, two of us,
     somewhere we can actually talk"

which has to become geography, a time window, a party size, and — the hard part
— a *style* constraint on the vibe axes.

Two paths, same output. With a model configured, an extraction prompt fills the
axes. With no model, a cue-word matcher does a coarser job. The fallback is not
a stub: the vocabulary in ``locales/*.yaml`` covers the phrasings people
actually use, so a keyless clone still resolves "quiet spot for a date" into
``energy=low, intimacy=high``. Anything the model adds beyond that is nuance,
not correctness.

Structural fields — date, party size, neighbourhood, price — are always parsed
deterministically. A model adds nothing to reading "friday" and can get it
wrong. The model is reserved for the genuinely fuzzy part, the style axes.

No language-detection step: every enabled locale's vocabulary is matched against
the whole string, so a query may switch languages mid-sentence. See
:mod:`barscout.lexicon`.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from .cities import City
from .lexicon import Lexicon, get_lexicon
from .llm import get_llm
from .vibe import ALL_TAGS, AXES, AXIS_BY_KEY, VibeVector

log = logging.getLogger(__name__)


@dataclass(slots=True)
class TimeWindow:
    """When the user wants to go. ``end`` is exclusive."""

    service_date: date
    start: time
    end: time

    def __str__(self) -> str:
        return f"{self.service_date.isoformat()} {self.start:%H:%M}-{self.end:%H:%M}"


@dataclass(slots=True)
class SearchIntent:
    """Fully resolved query. Everything downstream reads this, not the raw text."""

    raw_query: str
    city: str

    vibe: VibeVector = field(default_factory=VibeVector)
    neighborhoods: list[str] = field(default_factory=list)
    party_size: int = 2
    window: TimeWindow | None = None

    price_max: int | None = None
    include_walkin: bool = True
    require_availability: bool = True

    # What the extractor could not map onto an axis or tag. Kept for embedding
    # similarity so unusual asks ("somewhere that feels like a library") are not
    # simply discarded.
    residual_text: str = ""
    parsed_by: str = "rules"

    def describe(self) -> str:
        bits = [f'"{self.raw_query}"', f"style: {self.vibe.describe()}"]
        if self.neighborhoods:
            bits.append("in " + ", ".join(self.neighborhoods))
        if self.window:
            bits.append(f"on {self.window}")
        bits.append(f"party of {self.party_size}")
        return " | ".join(bits)


# ---------------------------------------------------------------------------
# Deterministic parsing pieces, shared by both paths
# ---------------------------------------------------------------------------


def parse_party_size(text: str, lexicon: Lexicon | None = None) -> int | None:
    lexicon = lexicon or get_lexicon()
    lowered = text.lower()
    # Digits first — "4 of us" is unambiguous and cheaper than word matching.
    for pattern in lexicon.party_size_patterns:
        match = re.search(pattern, lowered)
        if match:
            size = int(match.group(1))
            if 1 <= size <= 20:
                return size
    return lexicon.party_size(lowered)


def parse_time_window(
    text: str,
    *,
    today: date,
    default_start: time,
    default_end: time,
    lexicon: Lexicon | None = None,
) -> TimeWindow | None:
    """Resolve a service date and time range from loose phrasing.

    Deliberately conservative: when the text does not clearly name a day, return
    ``None`` and let the caller decide (usually "search the next N nights")
    rather than silently guessing tonight.
    """
    lexicon = lexicon or get_lexicon()
    lowered = text.lower()
    service_date: date | None = None

    relative = lexicon.relative_day(lowered)
    if relative == "today":
        service_date = today
    elif relative == "tomorrow":
        service_date = today + timedelta(days=1)
    else:
        iso = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
        if iso:
            service_date = date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
        else:
            service_date = _parse_numeric_date(text, today, lexicon)
            if service_date is None:
                weekday = lexicon.weekday(lowered)
                if weekday is not None:
                    ahead = (weekday - today.weekday()) % 7
                    service_date = today + timedelta(days=ahead or 7)

    if service_date is None:
        return None

    start, end = _parse_clock_range(lowered, default_start, default_end, lexicon)
    return TimeWindow(service_date=service_date, start=start, end=end)


def _parse_numeric_date(text: str, today: date, lexicon: Lexicon) -> date | None:
    """Month/day in whatever form the locale writes it. Groups are (month, day)."""
    for pattern in lexicon.date_numeric_patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        month, day = int(match.group(1)), int(match.group(2))
        # A month already past means they mean next year.
        year = today.year + (1 if month < today.month else 0)
        try:
            return date(year, month, day)
        except ValueError:
            continue
    return None


def _parse_clock_range(
    lowered: str, default_start: time, default_end: time, lexicon: Lexicon
) -> tuple[time, time]:
    is_daytime = lexicon.any_match(lowered, lexicon.daytime_markers)
    separators = lexicon.range_separator_group()
    markers = lexicon.hour_marker_group()

    span = re.search(
        rf"\b(\d{{1,2}})(?::(\d{{2}}))?\s*(?:{separators})\s*(\d{{1,2}})(?::(\d{{2}}))?",
        lowered,
    )
    if span:
        h1 = _to_evening_hour(int(span.group(1)), is_daytime)
        h2 = _to_evening_hour(int(span.group(3)), is_daytime)
        return time(h1, int(span.group(2) or 0)), time(h2, int(span.group(4) or 0))

    approximate = lexicon.any_match(lowered, lexicon.approximate_markers)
    prefixed = lexicon.has_clock_prefix(lowered)
    marker_group = rf"({markers})?" if markers else "()"
    single = re.search(rf"\b(\d{{1,2}})(?::(\d{{2}}))?\s*{marker_group}", lowered)
    if single and (single.group(3) or approximate or prefixed):
        hour = int(single.group(1))
        if not lexicon.is_am_marker(single.group(3)):
            hour = _to_evening_hour(hour, is_daytime)
        minute = int(single.group(2) or 0)
        start = time(hour, minute)
        # A stated time is a target, not a hard edge: widen it, or almost
        # nothing matches.
        return start, time(min(23, hour + 1), minute)

    return default_start, default_end


def _to_evening_hour(hour: int, is_daytime: bool) -> int:
    """Bar queries are overwhelmingly about the evening; 8 means 20:00."""
    if is_daytime:
        return hour
    return hour + 12 if 1 <= hour <= 11 else hour


def match_neighborhoods(text: str, city: City) -> list[str]:
    lowered = text.lower()
    hits = []
    for key, hood in city.neighborhoods.items():
        needles = {key.replace("_", " "), hood.display_name.lower()}
        if any(n and n in lowered for n in needles):
            hits.append(key)
    return hits


def parse_price_max(text: str, lexicon: Lexicon | None = None) -> int | None:
    lexicon = lexicon or get_lexicon()
    lowered = text.lower()
    if lexicon.any_match(lowered, lexicon.cheap_markers):
        return 2
    dollars = re.findall(r"\$+", text)
    if dollars:
        return min(4, max(len(d) for d in dollars))
    return None


def parse_tags(text: str, lexicon: Lexicon | None = None) -> set[str]:
    lexicon = lexicon or get_lexicon()
    return lexicon.tags(text.lower(), allowed=set(ALL_TAGS))


def parse_vibe_by_cues(text: str, lexicon: Lexicon | None = None) -> VibeVector:
    """Cue-word fallback for the vibe axes.

    Emphasis scales with how many distinct cues fired for that axis, so "really
    quiet, somewhere we can actually talk" weighs more than a passing "chill".
    """
    lexicon = lexicon or get_lexicon()
    lowered = text.lower()
    vector = VibeVector()

    for axis in AXES:
        low_hits, high_hits = lexicon.axis_hits(lowered, axis.key)
        if not low_hits and not high_hits:
            continue
        if low_hits and high_hits:
            # Contradictory cues ("lively but we want to talk") — record the
            # middle with low emphasis rather than picking a side.
            vector.with_axis(axis.key, 0.5, confidence=0.3)
            continue
        total = low_hits + high_hits
        emphasis = min(1.0, 0.5 + 0.25 * total)
        vector.with_axis(axis.key, 0.15 if low_hits else 0.85, confidence=emphasis)

    vector.tags = parse_tags(text, lexicon)
    return vector


# ---------------------------------------------------------------------------
# LLM extraction
# ---------------------------------------------------------------------------

_SYSTEM = """You convert a person's request for a bar into structured JSON.
You never invent constraints. If the text does not express an axis, omit it —
an omitted axis means "no preference", and guessing one silently filters out
good matches."""


def _extraction_prompt(text: str, city: City) -> str:
    axis_lines = "\n".join(
        f"- {a.key}: 0.0 = {a.low}, 1.0 = {a.high}. {a.description}" for a in AXES
    )
    return f"""Request: {text!r}

City: {city.display_name}
Known neighborhoods: {", ".join(sorted(city.neighborhoods))}
Known tags: {", ".join(ALL_TAGS)}

Style axes (only include axes the request actually expresses):
{axis_lines}

Return JSON exactly of this shape:
{{
  "axes": {{"<axis>": {{"value": 0.0-1.0, "emphasis": 0.0-1.0}}}},
  "tags": ["<tag>", ...],
  "neighborhoods": ["<key>", ...],
  "party_size": <int or null>,
  "price_max": <1-4 or null>,
  "include_walkin": <bool>,
  "residual": "<parts of the request no axis or tag captured>"
}}

"emphasis" is how strongly the person expressed that axis, not how extreme the
value is: "dead quiet" and "prefer somewhere calm" both have low values, but the
first has much higher emphasis."""


def _apply_llm_payload(intent: SearchIntent, payload: dict, city: City) -> None:
    for key, spec in (payload.get("axes") or {}).items():
        if key not in AXIS_BY_KEY:
            continue
        if isinstance(spec, dict):
            value, emphasis = spec.get("value"), spec.get("emphasis", 1.0)
        else:
            value, emphasis = spec, 1.0
        if value is None:
            continue
        intent.vibe.with_axis(key, float(value), confidence=float(emphasis))

    intent.vibe.tags |= {t for t in (payload.get("tags") or []) if t in ALL_TAGS}
    intent.neighborhoods = [
        n for n in (payload.get("neighborhoods") or []) if n in city.neighborhoods
    ]
    if payload.get("party_size"):
        intent.party_size = int(payload["party_size"])
    if payload.get("price_max"):
        intent.price_max = int(payload["price_max"])
    if payload.get("include_walkin") is not None:
        intent.include_walkin = bool(payload["include_walkin"])
    intent.residual_text = (payload.get("residual") or "").strip()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def parse_query(
    text: str,
    city: City,
    *,
    today: date | None = None,
    use_llm: bool = True,
) -> SearchIntent:
    """Turn a sentence into a :class:`SearchIntent`.

    Structural fields (date, party size, neighborhood, price) are always parsed
    deterministically — a model adds nothing to reading "friday" and can get it
    wrong. The model is used only for the genuinely fuzzy part, the style axes,
    and its output is merged over the cue-word baseline rather than replacing
    it, so a bad extraction degrades instead of erasing what we knew.
    """
    today = today or datetime.now().date()
    lexicon = get_lexicon()
    intent = SearchIntent(raw_query=text, city=city.key)

    intent.vibe = parse_vibe_by_cues(text, lexicon)
    intent.neighborhoods = match_neighborhoods(text, city)
    intent.party_size = parse_party_size(text, lexicon) or city.reference_party_size
    intent.price_max = parse_price_max(text, lexicon)
    intent.window = parse_time_window(
        text,
        today=today,
        default_start=city.prime_window.start,
        default_end=city.prime_window.end,
        lexicon=lexicon,
    )
    if lexicon.any_match(text.lower(), lexicon.walkin_markers):
        intent.require_availability = False

    if not use_llm:
        return intent

    provider = get_llm()
    if provider is None:
        log.debug("No LLM configured; using cue-word vibe extraction")
        return intent

    try:
        payload = provider.complete_json(_extraction_prompt(text, city), system=_SYSTEM)
    except Exception as exc:  # noqa: BLE001 - never let extraction break search
        log.warning("LLM query extraction failed (%s); keeping rule-based parse", exc)
        return intent

    try:
        _apply_llm_payload(intent, payload, city)
        intent.parsed_by = f"llm:{provider.name}"
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        log.warning("Malformed LLM extraction (%s); keeping rule-based parse", exc)

    return intent
