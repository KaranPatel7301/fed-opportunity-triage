"""Disk cache keyed by request.

SAM.gov caps a personal key with no role at 10 requests/day, so nothing is
fetched twice. Lookup order for every request: fixtures/ -> .cache/ -> network
(network only when TRIAGE_MODE=live). A fixture hit means the demo never
depends on a live API during the interview.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


class SourceError(RuntimeError):
    """A data source could not answer. kind names the cause; the message is short and never
    carries a URL, a key or a raw response, so it is safe to show to a user."""

    kind = "unavailable"


class QuotaError(SourceError):
    """A live call is needed but not allowed. Raised as-is when the source's quota is used up."""

    kind = "quota"


class OfflineMiss(QuotaError):
    """Offline mode, and the record is in neither the fixtures nor the cache."""

    kind = "offline_miss"


class MissingKey(QuotaError):
    """Live mode, but no API key is configured."""

    kind = "missing_key"


class SourceUnavailable(SourceError):
    """The source answered with an error status, or could not be reached."""

    kind = "unavailable"


class NotFound(SourceError):
    """The source answered, and the record does not exist."""

    kind = "not_found"


_URL = re.compile(r"https?://\S+")
_SECRET = re.compile(r"(?i)\b(api_key|apikey|key|token|access_token|secret)=[^&\s'\"]+")


def redact(text: str, limit: int = 200) -> str:
    """Last line of defence for error text shown to users: drop URLs (SAM.gov puts the key in
    the query string) and key=value secrets, and keep it short."""
    text = _SECRET.sub(r"\1=[redacted]", _URL.sub("[url]", str(text)))
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def cache_key(namespace: str, payload: dict[str, Any]) -> str:
    body = json.dumps(payload, sort_keys=True, default=str)
    return f"{namespace}-{hashlib.sha256(body.encode()).hexdigest()[:16]}"


class DiskCache:
    def __init__(self, *roots: Path):
        # first root is writable; the rest (fixtures) are read-only
        self.roots = [Path(r) for r in roots]
        self.roots[0].mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> Any | None:
        for root in self.roots:
            path = root / f"{key}.json"
            if path.exists():
                return json.loads(path.read_text())
        return None

    def put(self, key: str, value: Any) -> None:
        (self.roots[0] / f"{key}.json").write_text(json.dumps(value, indent=2, default=str))
