"""Reading the room from photographs.

Photos answer questions text cannot. Nobody writes "the lighting is about 15%",
but that is precisely what determines whether a bar works for the evening
someone described, and it is visible at a glance in any photo of the room.

Two outputs:

1.  **Environment attributes** feeding the vibe axes — light level, seating
    type, apparent crowd density, decor register, whether there is a view.
2.  **An authenticity signal.** The *mix* of photos matters independently of
    their content: a venue whose entire gallery is professionally lit and
    styled, with no customer snapshots, is being marketed rather than visited.
    Real popularity leaves a trail of mediocre phone photos of good drinks.

Cost discipline matters here — vision calls are the most expensive stage in the
pipeline. Photos are capped per venue, analysed once, and cached by content hash
so a re-run costs nothing. Without a vision provider configured, the whole
module degrades cleanly to ``None`` and the axes simply come from text alone.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .config import settings
from .llm import VisionProvider, get_vision
from .models import PhotoKind
from .vibe import SETTING_TAGS, VibeVector, aggregate_axis

log = logging.getLogger(__name__)

# Axes a photo can speak to. Photos are excellent on light, crowding and
# formality; they say nothing reliable about volume, so `energy` is left to the
# review text. Inferring loudness from a still image would be a confident guess
# dressed up as a measurement.
PHOTO_AXES = ("brightness", "density", "formality", "view", "novelty")

VISION_PROMPT = """You are analysing one photograph of a bar's interior to
describe its physical environment. Report only what is visible. Where you cannot
tell, use null — a null is far more useful to us than a guess.

Return JSON exactly:
{
  "brightness": 0.0-1.0,        // 0 = near dark/candlelit, 1 = bright daylight
  "density": 0.0-1.0,           // apparent crowding of the space when occupied
  "formality": 0.0-1.0,         // 0 = dive, 1 = formal/luxurious
  "view": 0.0-1.0,              // 0 = no outside view, 1 = the view is the point
  "novelty": 0.0-1.0,           // 0 = classic/timeless decor, 1 = of-the-moment
  "seating": ["bar_seats"|"booths"|"tables"|"patio"|"rooftop"|"garden"|"standing_room"],
  "features": ["fireplace"|"live_music"|"dj"|"basement"|"food_program"],
  "photo_kind": "user"|"professional",   // styled/lit shoot vs a customer's phone
  "people_visible": <int>,
  "caption": "<one sentence describing the room>"
}

For "photo_kind": professional photos show deliberate lighting, styling, clean
composition and no motion blur. User photos are handheld, unevenly lit, often
crowded or slightly blurry.
"""


@dataclass(slots=True)
class PhotoAnalysis:
    source_ref: str
    attributes: dict = field(default_factory=dict)
    kind: PhotoKind = PhotoKind.UNKNOWN
    caption: str | None = None
    people_visible: int | None = None
    analyzed_at: datetime | None = None

    @property
    def axis_readings(self) -> dict[str, float]:
        return {
            axis: float(self.attributes[axis])
            for axis in PHOTO_AXES
            if isinstance(self.attributes.get(axis), (int, float))
        }

    @property
    def tags(self) -> set[str]:
        found = set()
        for key in ("seating", "features"):
            for tag in self.attributes.get(key) or []:
                if tag in SETTING_TAGS:
                    found.add(tag)
        return found


@dataclass(slots=True)
class VenueVisionResult:
    """Aggregate of every analysed photo for one venue."""

    analyses: list[PhotoAnalysis] = field(default_factory=list)
    axes: dict[str, float] = field(default_factory=dict)
    confidence: dict[str, float] = field(default_factory=dict)
    tags: set[str] = field(default_factory=set)
    professional_ratio: float | None = None
    captions: list[str] = field(default_factory=list)

    @property
    def photo_count(self) -> int:
        return len(self.analyses)

    def to_vibe(self) -> VibeVector:
        vector = VibeVector(axes=dict(self.axes), confidence=dict(self.confidence))
        vector.tags = set(self.tags)
        return vector


class PhotoCache:
    """Content-addressed cache of vision results.

    Keyed on image bytes, not on the provider's photo reference: platforms
    reissue references and re-serve identical images, and paying twice for the
    same pixels is the easiest money to waste in this pipeline.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or (settings.data_dir / "cache" / "vision"))
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, digest: str) -> Path:
        return self.root / digest[:2] / f"{digest}.json"

    def get(self, image_bytes: bytes) -> dict | None:
        path = self._path(_digest(image_bytes))
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, image_bytes: bytes, payload: dict) -> None:
        path = self._path(_digest(image_bytes))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False))


def _digest(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()


def analyze_photo(
    image_bytes: bytes,
    source_ref: str,
    *,
    provider: VisionProvider | None = None,
    cache: PhotoCache | None = None,
    media_type: str = "image/jpeg",
) -> PhotoAnalysis | None:
    """Analyse one photo. Returns ``None`` if no provider is available."""
    cache = cache or PhotoCache()
    cached = cache.get(image_bytes)
    if cached is not None:
        return _to_analysis(source_ref, cached)

    provider = provider or get_vision()
    if provider is None:
        log.debug("No vision provider configured; skipping photo analysis")
        return None

    try:
        payload = provider.describe_image(image_bytes, VISION_PROMPT, media_type=media_type)
    except Exception as exc:  # noqa: BLE001 — a bad photo must not stop a crawl
        log.warning("Vision call failed for %s: %s", source_ref, exc)
        return None

    cache.put(image_bytes, payload)
    return _to_analysis(source_ref, payload)


def _to_analysis(source_ref: str, payload: dict) -> PhotoAnalysis:
    kind_raw = str(payload.get("photo_kind", "unknown")).lower()
    try:
        kind = PhotoKind(kind_raw)
    except ValueError:
        kind = PhotoKind.UNKNOWN

    people = payload.get("people_visible")
    return PhotoAnalysis(
        source_ref=source_ref,
        attributes={k: v for k, v in payload.items() if k not in ("caption", "photo_kind")},
        kind=kind,
        caption=payload.get("caption"),
        people_visible=int(people) if isinstance(people, (int, float)) else None,
        analyzed_at=datetime.now(timezone.utc),
    )


def aggregate(analyses: list[PhotoAnalysis]) -> VenueVisionResult:
    """Fold per-photo readings into one venue-level profile.

    User photos are weighted above professional ones for the environment axes.
    A PR shoot is lit and styled to flatter the room — it is evidence about the
    marketing budget, not about what the place looks like on a Friday night.
    """
    result = VenueVisionResult(analyses=analyses)
    if not analyses:
        return result

    readings: dict[str, list[tuple[float, float]]] = {axis: [] for axis in PHOTO_AXES}
    for analysis in analyses:
        weight = 1.0 if analysis.kind is PhotoKind.USER else 0.6
        for axis, value in analysis.axis_readings.items():
            readings[axis].append((value, weight))
        result.tags |= analysis.tags
        if analysis.caption:
            result.captions.append(analysis.caption)

    for axis, pairs in readings.items():
        value, confidence = aggregate_axis(pairs)
        if value is not None:
            result.axes[axis] = value
            result.confidence[axis] = confidence

    known = [a for a in analyses if a.kind is not PhotoKind.UNKNOWN]
    if known:
        professional = sum(1 for a in known if a.kind is PhotoKind.PROFESSIONAL)
        result.professional_ratio = professional / len(known)

    return result
