"""Settings. Every credential is bring-your-own-key; nothing ships in the repo."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BARSCOUT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- official APIs -----------------------------------------------------
    google_places_key: str | None = None
    besttime_private_key: str | None = None
    besttime_public_key: str | None = None
    yelp_key: str | None = None

    # --- language / vision models ------------------------------------------
    # Optional. Query parsing, vibe extraction and photo reading all degrade to
    # deterministic fallbacks when no model is configured, so a fresh clone with
    # no keys still returns a real ranking.
    llm_provider: str = "auto"          # auto | anthropic | openai | ollama | none
    llm_model: str | None = None
    vision_model: str | None = None
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    ollama_host: str | None = None

    # Vision is the expensive stage. Cap photos analysed per venue.
    max_photos_per_venue: int = 6

    # --- language ----------------------------------------------------------
    # Lexicons in locales/*.yaml, merged rather than selected, so a query can
    # mix languages without a detection step. Order is irrelevant.
    locales: list[str] = ["en", "zh"]

    # --- community adapter credentials -------------------------------------
    # Platform web clients authenticate with their own keys. Supply your own;
    # none ship with this repository.
    resy_api_key: str | None = None

    # --- community adapters ------------------------------------------------
    # Automated access to reservation platforms generally violates their ToS.
    # Off by default, and the registry prints a one-time notice when enabled.
    enable_community_adapters: bool = False

    # --- runtime -----------------------------------------------------------
    db_url: str = "sqlite:///barscout.db"
    requests_per_second: float = 1.0
    reputation_ttl_days: int = 7
    user_agent: str = "barscout/0.1 (+https://github.com/your-org/barscout)"

    cities_dir: Path = REPO_ROOT / "cities"
    data_dir: Path = REPO_ROOT / "data"

    def require(self, attr: str) -> str:
        value = getattr(self, attr, None)
        if not value:
            raise RuntimeError(
                f"Missing credential: BARSCOUT_{attr.upper()}. "
                "Copy .env.example to .env and fill it in."
            )
        return value


settings = Settings()
