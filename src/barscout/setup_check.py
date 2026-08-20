"""Configuration diagnostics — what is wired up and what each key unlocks.

Exists because the failure mode of a BYO-key tool is silent degradation. Every
axis in this system has a fallback, which is good for evaluation and bad for
diagnosis: without this report a user cannot tell whether a flat ranking means
"these bars are genuinely similar" or "you never set a key, so three of the four
axes are dark".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from sqlmodel import func, select

from .config import settings


class Level(str, Enum):
    OK = "ok"
    DEGRADED = "degraded"   # works, but on a fallback
    MISSING = "missing"     # a whole capability is dark
    WARN = "warn"


@dataclass
class Check:
    name: str
    level: Level
    detail: str
    unlocks: str = ""
    fix: str = ""


@dataclass
class DoctorReport:
    checks: list[Check] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def worst(self) -> Level:
        for level in (Level.MISSING, Level.DEGRADED, Level.WARN):
            if any(c.level is level for c in self.checks):
                return level
        return Level.OK

    def add(self, *args, **kwargs) -> None:
        self.checks.append(Check(*args, **kwargs))


def _table_counts() -> dict[str, int]:
    from .db import init_db, session_scope
    from .models import (
        AvailabilitySnapshot,
        ReviewDocument,
        SlotObservation,
        TrustAssessment,
        Venue,
        VenuePhoto,
        VibeProfile,
    )

    init_db()
    counts: dict[str, int] = {}
    with session_scope() as session:
        for label, model in (
            ("venues", Venue),
            ("reviews", ReviewDocument),
            ("photos", VenuePhoto),
            ("vibe_profiles", VibeProfile),
            ("trust_assessments", TrustAssessment),
            ("availability_snapshots", AvailabilitySnapshot),
            ("slot_observations", SlotObservation),
        ):
            counts[label] = session.exec(select(func.count()).select_from(model)).one()
        counts["analysed_photos"] = session.exec(
            select(func.count())
            .select_from(VenuePhoto)
            .where(VenuePhoto.analyzed_at != None)  # noqa: E711
        ).one()
    return counts


def run_doctor() -> DoctorReport:
    report = DoctorReport()

    # --- Google Places ----------------------------------------------------
    if settings.google_places_key:
        report.add(
            "Google Places",
            Level.OK,
            "key configured",
            unlocks="venue discovery, precise coordinates, ratings, review text, photos",
        )
    else:
        report.add(
            "Google Places",
            Level.MISSING,
            "no key — venues carry neighbourhood-centroid coordinates, no ratings, "
            "no review text",
            unlocks="the fit and trust axes both depend on review text",
            fix="BARSCOUT_GOOGLE_PLACES_KEY=... then `barscout seed --discover && barscout enrich`",
        )

    # --- LLM --------------------------------------------------------------
    from .llm import get_llm, get_vision

    llm = get_llm()
    if llm is not None:
        report.add(
            f"LLM ({llm.name})",
            Level.OK,
            f"model={settings.llm_model or 'provider default'}",
            unlocks="full vibe extraction and query parsing",
        )
    else:
        report.add(
            "LLM",
            Level.DEGRADED,
            "none configured — using cue-word parsing from locales/*.yaml",
            unlocks="richer style axes from review text",
            fix="set BARSCOUT_ANTHROPIC_API_KEY, BARSCOUT_OPENAI_API_KEY, "
            "or BARSCOUT_OLLAMA_HOST (local, free)",
        )

    vision = get_vision()
    if vision is not None:
        report.add(
            "Vision",
            Level.OK,
            f"model={settings.vision_model or 'same as LLM'}",
            unlocks="light level, seating, crowding read from photos; staged-photo detection",
        )
    else:
        report.add(
            "Vision",
            Level.DEGRADED,
            "no vision provider — environment axes come from review text only",
            unlocks="brightness, density and view axes; the photo authenticity signal",
            fix="BARSCOUT_VISION_MODEL with a vision-capable model",
        )

    # --- foot traffic -----------------------------------------------------
    if settings.besttime_private_key:
        report.add(
            "BestTime (foot traffic)",
            Level.OK,
            "key configured",
            unlocks="the strongest astroturf check: reviews rising faster than footfall",
        )
    else:
        report.add(
            "BestTime (foot traffic)",
            Level.DEGRADED,
            "no key — traffic_divergence cannot run",
            unlocks="cross-modal authenticity, and heat for walk-in-only bars",
            fix="BARSCOUT_BESTTIME_PRIVATE_KEY=...  (Google removed popular times "
            "from Places, so this gap has no free substitute)",
        )

    # --- availability -----------------------------------------------------
    from .adapters import available_adapters

    adapters = available_adapters()
    booking = {
        name: a
        for name, a in adapters.items()
        if getattr(a, "tier", "official") in ("community", "vendor")
    }
    if booking:
        report.add(
            "Availability",
            Level.WARN,
            f"community adapters enabled: {', '.join(sorted(booking))}",
            unlocks="scarcity, the only signal that cannot be bought",
            fix="endpoint shapes are unverified — run `barscout probe <adapter> "
            "--venue <slug> --date YYYY-MM-DD` and confirm before trusting output",
        )
    else:
        report.add(
            "Availability",
            Level.MISSING,
            "no booking adapter — scarcity is dark, so heat runs on a reputation prior",
            unlocks="the entire point of the project: how fast tables disappear",
            fix="BARSCOUT_ENABLE_COMMUNITY_ADAPTERS=true after reading the ToS note "
            "in src/barscout/adapters/community/base.py",
        )

    # --- data on disk -----------------------------------------------------
    try:
        report.counts = _table_counts()
    except Exception as exc:  # noqa: BLE001
        report.add("Database", Level.WARN, f"could not read: {exc}", fix="barscout init-db")
        return report

    counts = report.counts
    if counts["venues"] == 0:
        report.add("Venues", Level.MISSING, "none seeded", fix="barscout seed --city nyc")
    if counts["venues"] and counts["reviews"] == 0:
        report.add(
            "Review text",
            Level.MISSING,
            f"{counts['venues']} venues, 0 reviews — every fit score is the neutral "
            "'unknown' value, so style matching does nothing yet",
            fix="barscout enrich --city nyc",
        )
    if counts["reviews"] and counts["vibe_profiles"] == 0:
        report.add(
            "Vibe profiles",
            Level.MISSING,
            f"{counts['reviews']} reviews stored but no profiles built",
            fix="barscout profile --city nyc",
        )
    if counts["photos"] and not counts["analysed_photos"]:
        report.add(
            "Photo analysis",
            Level.DEGRADED,
            f"{counts['photos']} photo references stored, none analysed",
            fix="barscout photos --city nyc  (needs a vision provider)",
        )
    if counts["availability_snapshots"] == 0:
        report.add(
            "Booking history",
            Level.MISSING,
            "no snapshots — scarcity needs roughly 2-4 weeks of polling before it "
            "means anything",
            fix="barscout poll --city nyc, on a schedule",
        )
    elif counts["slot_observations"] < 50:
        report.add(
            "Booking history",
            Level.DEGRADED,
            f"{counts['slot_observations']} slot observations — thin; scores are "
            "damped until history accumulates",
        )

    return report
