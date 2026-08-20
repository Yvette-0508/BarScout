"""Tunable scoring weights.

Every number the ranker uses is loaded from ``config/weights.yaml`` and can be
overridden per-invocation. No module defines its own weight constants, because
the moment two places can define the same weight, one of them is silently wrong.

Three ways to tune, in increasing specificity:

* pick a named profile:  ``--profile scarcity-first``
* override single keys:  ``--set compose.trust=1.2 --set heat.hard_share=0.9``
* point at your own file: ``--weights ./my-weights.yaml``

Profiles are diffs deep-merged over ``default``, so a profile states only what
it changes and inherits the rest — which means adding a key to ``default``
automatically reaches every profile instead of being quietly missing from four
of them.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .config import REPO_ROOT

DEFAULT_WEIGHTS_PATH = REPO_ROOT / "config" / "weights.yaml"


class WeightError(ValueError):
    pass


def _deep_merge(base: dict, overlay: dict) -> dict:
    """Recursive merge; ``overlay`` wins at the leaves."""
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _coerce(raw: str) -> Any:
    lowered = raw.strip().lower()
    if lowered in ("true", "yes", "on"):
        return True
    if lowered in ("false", "no", "off"):
        return False
    if lowered in ("null", "none", ""):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


@dataclass
class Weights:
    """Dotted-path access over the merged weight tree.

    Reads go through :meth:`get` with an explicit default so a partially
    populated custom file cannot crash the ranker — it degrades to the
    documented default for whatever the user did not set.
    """

    data: dict
    profile: str = "default"
    source: Path | None = None
    overrides: tuple[str, ...] = ()

    # -- access ------------------------------------------------------------

    def get(self, path: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def f(self, path: str, default: float) -> float:
        value = self.get(path, default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def i(self, path: str, default: int) -> int:
        value = self.get(path, default)
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def b(self, path: str, default: bool) -> bool:
        value = self.get(path, default)
        return default if value is None else bool(value)

    def section(self, path: str) -> dict:
        value = self.get(path, {})
        return dict(value) if isinstance(value, dict) else {}

    def normalized(self, path: str, fallback: dict[str, float] | None = None) -> dict[str, float]:
        """A weight group rescaled to sum to 1.

        Applied on read rather than demanded of the file, so hand-edited weights
        do not have to add up — the common case when someone bumps one number to
        see what happens.
        """
        group = self.section(path)
        numeric = {k: float(v) for k, v in group.items() if isinstance(v, (int, float))}
        if not numeric:
            numeric = dict(fallback or {})
        total = sum(numeric.values())
        if total <= 0:
            n = len(numeric) or 1
            return {k: 1.0 / n for k in numeric} or {}
        return {k: v / total for k, v in numeric.items()}

    # -- mutation ----------------------------------------------------------

    def with_overrides(self, assignments: list[str] | tuple[str, ...]) -> Weights:
        """Apply ``dotted.path=value`` strings, returning a new instance."""
        data = copy.deepcopy(self.data)
        applied: list[str] = []
        for assignment in assignments:
            if "=" not in assignment:
                raise WeightError(f"Override must look like path.to.key=value, got {assignment!r}")
            path, raw = assignment.split("=", 1)
            path = path.strip()
            if not path:
                raise WeightError(f"Empty key in override {assignment!r}")
            node = data
            parts = path.split(".")
            for part in parts[:-1]:
                nxt = node.get(part)
                if not isinstance(nxt, dict):
                    nxt = {}
                    node[part] = nxt
                node = nxt
            node[parts[-1]] = _coerce(raw)
            applied.append(f"{path}={raw.strip()}")
        return Weights(
            data=data,
            profile=self.profile,
            source=self.source,
            overrides=self.overrides + tuple(applied),
        )

    def describe(self) -> str:
        bits = [f"profile={self.profile}"]
        if self.source:
            bits.append(f"file={self.source.name}")
        if self.overrides:
            bits.append("overrides=" + ",".join(self.overrides))
        return " ".join(bits)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.data, sort_keys=True, allow_unicode=True)


def list_profiles(path: Path | None = None) -> list[str]:
    raw = _read(path or DEFAULT_WEIGHTS_PATH)
    return sorted(raw.get("profiles", {}))


def _read(path: Path) -> dict:
    if not path.exists():
        raise WeightError(f"No weights file at {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "profiles" not in loaded:
        raise WeightError(f"{path} has no top-level 'profiles:' key")
    return loaded


def load_weights(
    profile: str = "default",
    *,
    path: Path | None = None,
    overrides: list[str] | None = None,
) -> Weights:
    """Load ``profile``, deep-merged over ``default``, then apply overrides."""
    resolved = Path(path or DEFAULT_WEIGHTS_PATH)
    raw = _read(resolved)
    profiles = raw["profiles"]

    if "default" not in profiles:
        raise WeightError(f"{resolved} must define a 'default' profile")
    if profile not in profiles:
        known = ", ".join(sorted(profiles))
        raise WeightError(f"Unknown profile '{profile}'. Available: {known}")

    merged = profiles["default"]
    if profile != "default":
        merged = _deep_merge(merged, profiles[profile] or {})

    weights = Weights(data=merged, profile=profile, source=resolved)
    if overrides:
        weights = weights.with_overrides(overrides)
    return weights
