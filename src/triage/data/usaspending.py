"""USAspending award search (https://api.usaspending.gov, no key required).

Used by the competitive intel agent to find incumbents and price history.
Offline mode filters fixtures/usaspending/awards.json with the same semantics
as the live filter, so the agent's tool calls behave the same either way.
"""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

import httpx

from triage.config import settings
from triage.data.cache import DiskCache, QuotaError, SourceUnavailable, cache_key

AWARD_SEARCH_URL = "https://api.usaspending.gov/api/v2/search/spending_by_award/"
FIELDS = [
    "Award ID",
    "Recipient Name",
    "Award Amount",
    "Start Date",
    "End Date",
    "Awarding Agency",
    "Awarding Sub Agency",
    "Description",
    "NAICS",
]


class UsaSpendingClient:
    def __init__(self) -> None:
        self.cache = DiskCache(settings.cache_dir / "usaspending", settings.fixtures_dir / "usaspending")

    def search_awards(
        self,
        keywords: list[str] | None = None,
        agency: str | None = None,
        naics: str | None = None,
        years_back: int = 5,
        limit: int = 10,
        subagency: str | None = None,
        as_of: str | None = None,
    ) -> list[dict[str, Any]]:
        """as_of (YYYY-MM-DD) ends the search window on that date instead of today, so a pinned run
        asks USAspending the same question every time."""
        if settings.award_source == "fixtures":
            return self._local(keywords, agency, naics, limit, subagency)
        args = {"keywords": keywords, "agency": agency, "subagency": subagency, "naics": naics,
                "years_back": years_back, "limit": limit} | ({"as_of": as_of} if as_of else {})
        key = cache_key("awards", args)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        if not settings.live:
            return self._local(keywords, agency, naics, limit, subagency)

        today = date.fromisoformat(as_of) if as_of else date.today()
        filters: dict[str, Any] = {
            "award_type_codes": ["A", "B", "C", "D"],  # contracts only
            "time_period": [{"start_date": f"{today.year - years_back}-01-01", "end_date": today.isoformat()}],
        }
        if keywords:
            filters["keywords"] = keywords
        if subagency:
            filters["agencies"] = [{"type": "awarding", "tier": "subtier", "name": subagency}]
        elif agency:
            filters["agencies"] = [{"type": "awarding", "tier": "toptier", "name": agency}]
        if naics:
            filters["naics_codes"] = {"require": [naics]}
        body = {"filters": filters, "fields": FIELDS, "limit": limit, "page": 1, "sort": "Award Amount", "order": "desc"}
        try:
            resp = httpx.post(AWARD_SEARCH_URL, json=body, timeout=60)
        except httpx.HTTPError as exc:
            raise SourceUnavailable(f"USAspending could not be reached ({type(exc).__name__})") from None
        if resp.status_code == 429:
            raise QuotaError("USAspending rate limit reached")
        if resp.is_error:
            raise SourceUnavailable(f"USAspending returned HTTP {resp.status_code}") from None
        rows = resp.json().get("results", [])
        self.cache.put(key, rows)
        return rows

    def _local(self, keywords, agency, naics, limit, subagency=None) -> list[dict[str, Any]]:
        path = settings.fixtures_dir / "usaspending" / "awards.json"
        rows = json.loads(path.read_text()) if path.exists() else []
        words = [w.lower() for k in (keywords or []) for w in re.findall(r"\w+", k)]

        def keep(r: dict[str, Any]) -> bool:
            if agency and agency.lower() not in str(r.get("Awarding Agency", "")).lower():
                return False
            if subagency and subagency.lower() not in str(r.get("Awarding Sub Agency", "")).lower():
                return False
            if naics and str(r.get("NAICS", "")) != naics:
                return False
            if words and not any(w in str(r.get("Description", "")).lower() for w in words):
                return False
            return True

        rows = sorted(filter(keep, rows), key=lambda r: r.get("Award Amount", 0), reverse=True)
        return rows[:limit]
