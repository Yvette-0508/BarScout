"""Language vocabulary, loaded from ``locales/*.yaml``.

``vibe.py`` defines the style *space* — which axes exist, what their poles mean.
This module defines how *language* maps into that space. Keeping the two apart
means adding a language is adding a data file, and fixing a cue word never
touches the scoring engine.

Locales are merged rather than selected, so a query can mix languages without a
detection step — a neighbourhood name in one language and a style word in
another parse correctly in the same sentence, because every enabled locale's
cues are matched against the whole string.

Two matching modes, chosen per locale:

``word``
    Word-boundary regex. Correct for space-delimited languages — without it
    "new" matches "newest" and "sat" matches "saturate".
``substring``
    Plain containment, for languages that are not space-delimited.
"""

from __future__ import annotations

import functools
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import REPO_ROOT, settings

log = logging.getLogger(__name__)

LOCALES_DIR = REPO_ROOT / "locales"

# Languages without word delimiters, where word-boundary regex does not apply.
NON_DELIMITED = {"zh", "ja", "ko", "th"}

WEEKDAY_INDEX = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


@dataclass(slots=True)
class Cue:
    """One vocabulary item and how it must be matched."""

    text: str
    locale: str
    substring: bool

    def matches(self, haystack_lower: str) -> bool:
        if self.substring:
            return self.text in haystack_lower
        return re.search(rf"(?<!\w){re.escape(self.text)}(?!\w)", haystack_lower) is not None


@dataclass
class Lexicon:
    """Merged vocabulary across all enabled locales."""

    locales: tuple[str, ...] = ()
    axis_cues: dict[str, dict[str, list[Cue]]] = field(default_factory=dict)
    strong_cues: dict[str, list[tuple[Cue, float]]] = field(default_factory=dict)
    tag_aliases: dict[str, list[Cue]] = field(default_factory=dict)
    weekdays: list[tuple[Cue, int]] = field(default_factory=list)
    relative_days: dict[str, list[Cue]] = field(default_factory=dict)
    party_words: list[tuple[Cue, int]] = field(default_factory=list)
    approximate_markers: list[Cue] = field(default_factory=list)
    daytime_markers: list[Cue] = field(default_factory=list)
    cheap_markers: list[Cue] = field(default_factory=list)
    walkin_markers: list[Cue] = field(default_factory=list)

    # Language-specific regex fragments, merged across locales.
    party_size_patterns: list[str] = field(default_factory=list)
    date_numeric_patterns: list[str] = field(default_factory=list)
    range_separators: list[str] = field(default_factory=list)
    hour_markers: list[str] = field(default_factory=list)
    clock_prefixes: list[str] = field(default_factory=list)
    am_markers: list[str] = field(default_factory=list)
    sentence_terminators: str = ""

    # -- compiled patterns -------------------------------------------------

    def range_separator_group(self) -> str:
        """Alternation of every time-range separator, longest first."""
        if not self.range_separators:
            return "-"
        ordered = sorted(set(self.range_separators), key=len, reverse=True)
        return "|".join(re.escape(s) for s in ordered)

    def hour_marker_group(self) -> str:
        if not self.hour_markers:
            return ""
        ordered = sorted(set(self.hour_markers), key=len, reverse=True)
        return "|".join(re.escape(m) for m in ordered)

    def is_am_marker(self, marker: str | None) -> bool:
        return bool(marker) and marker.lower() in {m.lower() for m in self.am_markers}

    def has_clock_prefix(self, text_lower: str) -> bool:
        """Whether a number in the text is introduced as a clock time.

        Needed for languages that mark the time before the number rather than
        after it. Without it, "friday at 9" has no signal that 9 is an hour —
        and treating every bare number as one misreads "9 people".
        """
        for prefix in self.clock_prefixes:
            if re.search(rf"(?<!\w){re.escape(prefix.lower())}\s+\d", text_lower):
                return True
        return False

    def sentence_split_pattern(self) -> str:
        terminators = self.sentence_terminators or ".!?"
        return rf"(?<=[{re.escape(terminators)}])\s*"

    # -- lookups -----------------------------------------------------------

    def axis_hits(self, text_lower: str, axis_key: str) -> tuple[int, int]:
        """(low_hits, high_hits) for one axis."""
        poles = self.axis_cues.get(axis_key, {})
        low = sum(1 for cue in poles.get("low", []) if cue.matches(text_lower))
        high = sum(1 for cue in poles.get("high", []) if cue.matches(text_lower))
        return low, high

    def strong_hits(self, text_lower: str) -> list[tuple[str, float]]:
        """(axis_key, absolute_value) for every strong cue present."""
        hits: list[tuple[str, float]] = []
        for axis_key, cues in self.strong_cues.items():
            for cue, value in cues:
                if cue.matches(text_lower):
                    hits.append((axis_key, value))
        return hits

    def tags(self, text_lower: str, allowed: set[str] | None = None) -> set[str]:
        found = {
            tag
            for tag, cues in self.tag_aliases.items()
            if any(cue.matches(text_lower) for cue in cues)
        }
        return found & allowed if allowed is not None else found

    def weekday(self, text_lower: str) -> int | None:
        for cue, index in self.weekdays:
            if cue.matches(text_lower):
                return index
        return None

    def relative_day(self, text_lower: str) -> str | None:
        for key, cues in self.relative_days.items():
            if any(cue.matches(text_lower) for cue in cues):
                return key
        return None

    def party_size(self, text_lower: str) -> int | None:
        for cue, size in self.party_words:
            if cue.matches(text_lower):
                return size
        return None

    def any_match(self, text_lower: str, cues: list[Cue]) -> bool:
        return any(cue.matches(text_lower) for cue in cues)


def _as_cues(values, locale: str, substring: bool) -> list[Cue]:
    if not values:
        return []
    if isinstance(values, str):
        values = [values]
    return [Cue(str(v).lower(), locale, substring) for v in values]


def _load_file(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def build_lexicon(locales: tuple[str, ...], directory: Path | None = None) -> Lexicon:
    """Merge the named locale files. Later locales append, never replace."""
    root = Path(directory or LOCALES_DIR)
    lexicon = Lexicon(locales=locales)

    for locale in locales:
        path = root / f"{locale}.yaml"
        if not path.exists():
            log.warning("No lexicon for locale %r at %s; skipping", locale, path)
            continue
        raw = _load_file(path)
        substring = locale in NON_DELIMITED

        for axis_key, poles in (raw.get("axis_cues") or {}).items():
            target = lexicon.axis_cues.setdefault(axis_key, {"low": [], "high": []})
            for pole in ("low", "high"):
                target[pole].extend(_as_cues((poles or {}).get(pole), locale, substring))

        for axis_key, mapping in (raw.get("strong_cues") or {}).items():
            bucket = lexicon.strong_cues.setdefault(axis_key, [])
            for phrase, value in (mapping or {}).items():
                bucket.append((Cue(str(phrase).lower(), locale, substring), float(value)))

        for tag, aliases in (raw.get("tag_aliases") or {}).items():
            lexicon.tag_aliases.setdefault(tag, []).extend(
                _as_cues(aliases, locale, substring)
            )

        for name, aliases in (raw.get("weekdays") or {}).items():
            index = WEEKDAY_INDEX.get(name.lower())
            if index is None:
                log.warning("Unknown weekday key %r in %s", name, path)
                continue
            for cue in _as_cues(aliases, locale, substring):
                lexicon.weekdays.append((cue, index))

        for key, aliases in (raw.get("relative_days") or {}).items():
            lexicon.relative_days.setdefault(key, []).extend(
                _as_cues(aliases, locale, substring)
            )

        for size, aliases in (raw.get("party_words") or {}).items():
            for cue in _as_cues(aliases, locale, substring):
                lexicon.party_words.append((cue, int(size)))

        for attr in (
            "approximate_markers",
            "daytime_markers",
            "cheap_markers",
            "walkin_markers",
        ):
            getattr(lexicon, attr).extend(_as_cues(raw.get(attr), locale, substring))

        patterns = raw.get("patterns") or {}
        lexicon.party_size_patterns.extend(patterns.get("party_size") or [])
        lexicon.date_numeric_patterns.extend(patterns.get("date_numeric") or [])
        lexicon.range_separators.extend(patterns.get("range_separators") or [])
        lexicon.hour_markers.extend(patterns.get("hour_markers") or [])
        lexicon.clock_prefixes.extend(patterns.get("clock_prefixes") or [])
        lexicon.am_markers.extend(patterns.get("am_markers") or [])
        lexicon.sentence_terminators += patterns.get("sentence_terminators") or ""

    # Longest cue first: "japanese whisky" must win over "whisky", and
    # "elbow to elbow" over "elbow".
    for poles in lexicon.axis_cues.values():
        for pole in poles:
            poles[pole].sort(key=lambda c: -len(c.text))
    for bucket in lexicon.strong_cues.values():
        bucket.sort(key=lambda pair: -len(pair[0].text))
    for cues in lexicon.tag_aliases.values():
        cues.sort(key=lambda c: -len(c.text))
    lexicon.party_words.sort(key=lambda pair: -len(pair[0].text))

    return lexicon


@functools.lru_cache(maxsize=8)
def _cached(locales: tuple[str, ...]) -> Lexicon:
    return build_lexicon(locales)


def get_lexicon(locales: tuple[str, ...] | None = None) -> Lexicon:
    """The active lexicon, from ``BARSCOUT_LOCALES``."""
    if locales is None:
        locales = tuple(settings.locales)
    return _cached(tuple(locales))


def available_locales(directory: Path | None = None) -> list[str]:
    root = Path(directory or LOCALES_DIR)
    if not root.exists():
        return []
    return sorted(p.stem for p in root.glob("*.yaml"))
