"""Building a venue's vibe profile from evidence.

Three sources, deliberately weighted differently:

**Review text** is the best evidence for how a room *feels* — volume, whether
you can hold a conversation, how long the wait is. It is also the only source
that describes the place on a busy night rather than at a photo shoot.

**Photos** are the best evidence for what a room physically *is*: light level,
seating, crowding, register. See :mod:`barscout.vision`.

**Editorial copy** is the weakest, and is used last. A venue's own description
and its press coverage describe the room as its marketing wishes it to be. Where
copy and reviews disagree — "intimate hideaway" against forty people saying they
could not hear each other — the reviews win, and the disagreement is itself
worth recording: a large gap between claimed and reported atmosphere is a decent
proxy for over-marketing.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from .lexicon import Lexicon, get_lexicon
from .llm import get_llm
from .vibe import ALL_TAGS, AXES, AXIS_BY_KEY, VibeVector, aggregate_axis
from .vision import VenueVisionResult

log = logging.getLogger(__name__)

# Evidence weights per source, per axis reading.
WEIGHT_REVIEW = 1.0
WEIGHT_PHOTO = 0.8
WEIGHT_EDITORIAL = 0.35

# Strong cues ("couldn't hear each other") carry more weight than directional
# mood words ("chill"), because they describe a consequence rather than an
# impression and are harder to write without meaning them. Both vocabularies
# live in locales/*.yaml.
WEIGHT_STRONG_CUE = 1.0
WEIGHT_DIRECTIONAL_CUE = 0.4

_EXTRACTION_SYSTEM = """You read bar reviews and report the room's atmosphere on
fixed axes. Report only what the reviews support. Omit any axis the text does
not speak to — a missing axis is correct and useful; an invented one corrupts
the ranking."""


@dataclass(slots=True)
class ProfileEvidence:
    review_count: int = 0
    photo_count: int = 0
    editorial_count: int = 0
    quotes: dict[str, list[str]] = field(default_factory=dict)
    marketing_gap: float | None = None


@dataclass(slots=True)
class VenueProfile:
    vibe: VibeVector
    summary: str | None = None
    evidence: ProfileEvidence = field(default_factory=ProfileEvidence)

    def describe(self) -> str:
        return self.summary or self.vibe.describe()


def extract_axes_by_cues(
    texts: list[str], lexicon: Lexicon | None = None
) -> dict[str, list[tuple[float, float]]]:
    """Cue-phrase readings per axis. Works with no model configured."""
    lexicon = lexicon or get_lexicon()
    readings: dict[str, list[tuple[float, float]]] = {}

    for text in texts:
        lowered = " ".join(text.lower().split())

        for axis_key, value in lexicon.strong_hits(lowered):
            readings.setdefault(axis_key, []).append((value, WEIGHT_STRONG_CUE))

        for axis in AXES:
            low, high = lexicon.axis_hits(lowered, axis.key)
            if low and not high:
                readings.setdefault(axis.key, []).append((0.25, WEIGHT_DIRECTIONAL_CUE))
            elif high and not low:
                readings.setdefault(axis.key, []).append((0.75, WEIGHT_DIRECTIONAL_CUE))

    return readings


def extract_tags_by_cues(texts: list[str], lexicon: Lexicon | None = None) -> set[str]:
    lexicon = lexicon or get_lexicon()
    found: set[str] = set()
    for text in texts:
        found |= lexicon.tags(text.lower(), allowed=set(ALL_TAGS))
    return found


def _llm_prompt(texts: list[str]) -> str:
    axis_lines = "\n".join(f"- {a.key}: 0.0 = {a.low}, 1.0 = {a.high}" for a in AXES)
    joined = "\n---\n".join(t.strip()[:800] for t in texts[:40])
    return f"""Reviews:
{joined}

Axes:
{axis_lines}

Return JSON:
{{
  "axes": {{"<axis>": {{"value": 0.0-1.0, "support": <how many reviews back this>}}}},
  "tags": ["<from: {", ".join(ALL_TAGS)}>"],
  "summary": "<one sentence a person would recognise the place from>",
  "quotes": {{"<axis>": "<short verbatim quote supporting it>"}}
}}"""


def profile_from_evidence(
    *,
    review_texts: list[str] | None = None,
    vision: VenueVisionResult | None = None,
    editorial_texts: list[str] | None = None,
    use_llm: bool = True,
) -> VenueProfile:
    """Fuse all evidence into one :class:`VibeVector`.

    Readings are pooled per axis and combined by
    :func:`barscout.vibe.aggregate_axis`, which lowers confidence when sources
    disagree. That matters more than it sounds: a bar that is calm at 6pm and
    unbearable at 11pm produces genuinely contradictory reviews, and the honest
    output is a mid value we admit to being unsure about — not a confident
    average that is wrong at both times of night.
    """
    review_texts = review_texts or []
    editorial_texts = editorial_texts or []
    evidence = ProfileEvidence(
        review_count=len(review_texts),
        photo_count=vision.photo_count if vision else 0,
        editorial_count=len(editorial_texts),
    )

    pooled: dict[str, list[tuple[float, float]]] = {}

    for axis_key, readings in extract_axes_by_cues(review_texts).items():
        pooled.setdefault(axis_key, []).extend(
            (value, weight * WEIGHT_REVIEW) for value, weight in readings
        )

    if vision:
        for axis_key, value in vision.axes.items():
            confidence = vision.confidence.get(axis_key, 0.6)
            pooled.setdefault(axis_key, []).append((value, WEIGHT_PHOTO * confidence))

    editorial_axes = extract_axes_by_cues(editorial_texts)
    for axis_key, readings in editorial_axes.items():
        pooled.setdefault(axis_key, []).extend(
            (value, weight * WEIGHT_EDITORIAL) for value, weight in readings
        )

    tags = extract_tags_by_cues(review_texts) | (vision.tags if vision else set())
    summary: str | None = None
    quotes: dict[str, list[str]] = {}

    if use_llm and review_texts:
        provider = get_llm()
        if provider is not None:
            try:
                payload = provider.complete_json(
                    _llm_prompt(review_texts), system=_EXTRACTION_SYSTEM
                )
                for axis_key, spec in (payload.get("axes") or {}).items():
                    if axis_key not in AXIS_BY_KEY:
                        continue
                    if isinstance(spec, dict):
                        value = spec.get("value")
                        support = float(spec.get("support", 1) or 1)
                    else:
                        value, support = spec, 1.0
                    if value is None:
                        continue
                    # Cap the model's influence: it reads the same reviews the
                    # cue matcher does, so letting support scale without limit
                    # would double-count one body of evidence.
                    weight = min(3.0, support) * WEIGHT_REVIEW
                    pooled.setdefault(axis_key, []).append((float(value), weight))
                tags |= {t for t in (payload.get("tags") or []) if t in ALL_TAGS}
                summary = (payload.get("summary") or "").strip() or None
                for axis_key, quote in (payload.get("quotes") or {}).items():
                    if axis_key in AXIS_BY_KEY and quote:
                        quotes.setdefault(axis_key, []).append(str(quote)[:200])
            except Exception as exc:  # noqa: BLE001
                log.warning("LLM vibe extraction failed: %s", exc)

    vector = VibeVector()
    for axis_key, readings in pooled.items():
        value, confidence = aggregate_axis(readings)
        if value is not None:
            vector.with_axis(axis_key, value, confidence=confidence)
    vector.tags = tags

    evidence.quotes = quotes
    evidence.marketing_gap = marketing_gap(review_texts, editorial_texts)

    return VenueProfile(vibe=vector, summary=summary, evidence=evidence)


def marketing_gap(review_texts: list[str], editorial_texts: list[str]) -> float | None:
    """How far the marketing copy diverges from what customers report.

    Computed on the axes both sources speak to. Not a fraud signal on its own —
    copy is always flattering — but a persistent, large gap is a useful hint
    that the hype is being generated rather than earned, and it feeds the
    press-without-demand check in :mod:`barscout.trust`.
    """
    if not review_texts or not editorial_texts:
        return None

    from_reviews = extract_axes_by_cues(review_texts)
    from_copy = extract_axes_by_cues(editorial_texts)
    shared = set(from_reviews) & set(from_copy)
    if not shared:
        return None

    gaps = []
    for axis_key in shared:
        review_value, _ = aggregate_axis(from_reviews[axis_key])
        copy_value, _ = aggregate_axis(from_copy[axis_key])
        if review_value is not None and copy_value is not None:
            gaps.append(abs(review_value - copy_value))
    return round(sum(gaps) / len(gaps), 4) if gaps else None


def sentence_split(text: str, lexicon: Lexicon | None = None) -> list[str]:
    """Split on the terminators of every enabled locale.

    Not all languages put a space after a full stop, so the pattern comes from
    the lexicon rather than assuming English punctuation.
    """
    lexicon = lexicon or get_lexicon()
    return [s.strip() for s in re.split(lexicon.sentence_split_pattern(), text) if s.strip()]
