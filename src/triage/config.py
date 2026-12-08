"""Runtime settings, read once from the environment (.env supported)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")


def _float(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else None


@dataclass(frozen=True)
class Settings:
    fast_model: str = os.getenv("TRIAGE_FAST_MODEL", "claude-sonnet-5-5")
    strong_model: str = os.getenv("TRIAGE_STRONG_MODEL", "claude-opus-5-5")
    sam_api_key: str = os.getenv("SAM_API_KEY", "")
    mode: str = os.getenv("TRIAGE_MODE", "offline")  # offline | live
    cache_dir: Path = REPO_ROOT / os.getenv("TRIAGE_CACHE_DIR", ".cache")
    fixtures_dir: Path = REPO_ROOT / "fixtures"
    skills_dir: Path = REPO_ROOT / "skills"
    runs_dir: Path = REPO_ROOT / "runs"
    # replay cache: same inputs -> same model output, no API call (set TRIAGE_LLM_CACHE=0 to disable)
    llm_cache: bool = os.getenv("TRIAGE_LLM_CACHE", "1") != "0"
    # where award rows come from: "auto" (live: cache then network; offline: cache then fixtures) or
    # "fixtures" (the bundled corpus only, never a cached live response): evals pin this
    award_source: str = os.getenv("TRIAGE_AWARD_SOURCE", "auto")

    def price(self, model: str) -> tuple[float | None, float | None]:
        """USD per million (input, output) tokens, if configured."""
        if model == self.strong_model:
            return _float("PRICE_STRONG_INPUT"), _float("PRICE_STRONG_OUTPUT")
        return _float("PRICE_FAST_INPUT"), _float("PRICE_FAST_OUTPUT")

    @property
    def live(self) -> bool:
        return self.mode == "live"


settings = Settings()
