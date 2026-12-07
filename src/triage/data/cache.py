"""Disk cache keyed by request.

SAM.gov caps a personal key with no role at 10 requests/day, so nothing is
fetched twice. Lookup order for every request: fixtures/ -> .cache/ -> network
(network only when TRIAGE_MODE=live). A fixture hit means the demo never
depends on a live API during the interview.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class QuotaError(RuntimeError):
    """Raised when a live call is needed but not allowed (offline mode, no key, or quota hit)."""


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
