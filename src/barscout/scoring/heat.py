"""Heat — composite demand, split by how expensive each signal is to fake.

The central move: heat is **not** a flat weighted average of scarcity, momentum,
footfall and press. Those signals differ enormously in what it costs to
manufacture one, so they are split into two pools and only one of them is
discounted by the trust estimate.

    heat = hard_share · HARD  +  (1 − hard_share) · trust · SOFT

``HARD``  scarcity, foot traffic — faking these means real bookings or real
          bodies. Left undiscounted: if tables genuinely vanish, the venue is
          genuinely in demand, whatever its reviews look like.
``SOFT``  review velocity, editorial coverage — a few hundred dollars, or a PR
          retainer. Multiplied by trust, so manipulation attenuates exactly the
          signals that were manipulable and leaves the rest intact.

Applying trust to the whole score instead would punish a venue for having bought
reviews even when its booking pressure is real and measured — the wrong answer,
since the bookings are the better evidence.

The signals also live on wildly different time resolutions: awards move yearly,
ratings monthly, review velocity weekly, footfall daily, slot decay by the
minute. Averaging across that range lets the slow signals swamp the fast ones,
and the fast ones are the ones that answer "is this hot *now*". Hence the fast
signals dominate ``HARD`` and the slow ones are confined to ``SOFT``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..weights import Weights


@dataclass(slots=True)
class HeatInput:
    """All demand signals, each optional. Everything is 0..1 except the z-scores."""

    scarcity: float | None = None
    traffic: float | None = None
    momentum: float | None = None
    editorial: float | None = None
    trust: float = 1.0
    reputation_prior: float | None = None  # cold-start stand-in, 0..1
    history_days: int = 0


@dataclass(slots=True)
class HeatResult:
    heat: float                       # 0-100
    hard: float | None = None
    soft: float | None = None
    mode: str = "cold"
    features: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def explain(self) -> str:
        bits = []
        if self.hard is not None:
            bits.append(f"hard={self.hard:.2f}")
        if self.soft is not None:
            bits.append(f"soft={self.soft:.2f}")
        bits.extend(self.notes)
        return ", ".join(bits)


def _pool(values: dict[str, float | None], weights: dict[str, float]) -> float | None:
    """Weighted mean over present values, renormalised.

    A venue missing a signal must not be scored as though that signal were zero
    — absent footfall data is ignorance, not emptiness.
    """
    present = {k: v for k, v in values.items() if v is not None}
    if not present:
        return None
    subset = {k: weights.get(k, 0.0) for k in present}
    total = sum(subset.values())
    if total <= 0:
        return sum(present.values()) / len(present)
    return sum(present[k] * subset[k] for k in present) / total


def compute(data: HeatInput, weights: Weights) -> HeatResult:
    hard_share = weights.f("heat.hard_share", 0.75)
    hard_weights = weights.normalized("heat.hard", {"scarcity": 0.62, "traffic": 0.38})
    soft_weights = weights.normalized("heat.soft", {"momentum": 0.70, "editorial": 0.30})

    hard = _pool({"scarcity": data.scarcity, "traffic": data.traffic}, hard_weights)
    soft = _pool({"momentum": data.momentum, "editorial": data.editorial}, soft_weights)

    trust = max(0.0, min(1.0, data.trust))
    notes: list[str] = []
    features: dict[str, float] = {"_trust_applied": round(trust, 3)}

    warming_after = weights.i("cold_start.warming_after_days", 7)
    full_after = weights.i("cold_start.full_after_days", 28)
    if data.history_days >= full_after:
        mode = "full"
    elif data.history_days >= warming_after:
        mode = "warming"
    else:
        mode = "cold"

    discounted_soft = None if soft is None else soft * trust
    if soft is not None and trust < 0.95:
        notes.append(f"soft signals discounted {trust:.2f}x for authenticity")

    if hard is None and discounted_soft is None:
        # Nothing measured at all. Fall back to the reputation prior so a fresh
        # install still ranks — explicitly labelled, never silently.
        prior = data.reputation_prior
        if prior is None:
            return HeatResult(0.0, None, None, mode, features, ["no demand signals"])
        notes.append("cold start: reputation prior only")
        return HeatResult(round(100 * 0.45 * prior, 2), None, None, mode, features, notes)

    if hard is None:
        # Soft-only. Cap it: bought reviews must never be able to reach the top
        # of the ranking on their own, no matter how favourable they look.
        cap = 0.55
        notes.append(f"no hard signals; soft-only score capped at {cap:.0%}")
        blended = min(cap, discounted_soft or 0.0)
    elif discounted_soft is None:
        notes.append("hard signals only")
        blended = hard
    else:
        blended = hard_share * hard + (1 - hard_share) * discounted_soft

    if hard is not None:
        features["hard"] = round(hard, 4)
    if soft is not None:
        features["soft_raw"] = round(soft, 4)
        features["soft_discounted"] = round(discounted_soft or 0.0, 4)
    features["_hard_share"] = round(hard_share, 3)

    return HeatResult(
        heat=round(100 * max(0.0, min(1.0, blended)), 2),
        hard=None if hard is None else round(hard, 4),
        soft=None if soft is None else round(soft, 4),
        mode=mode,
        features=features,
        notes=notes,
    )


def review_velocity_to_unit(z: float | None) -> float | None:
    """Map a review-velocity z-score onto 0..1 for the soft pool."""
    if z is None:
        return None
    return 1.0 / (1.0 + math.exp(-1.1 * (z - 1.0)))


def editorial_to_unit(count_90d: int | None, *, saturate_at: int = 6) -> float | None:
    """Recent editorial mentions, saturating — the tenth write-up means little
    more than the fifth."""
    if count_90d is None:
        return None
    return min(1.0, count_90d / saturate_at)
