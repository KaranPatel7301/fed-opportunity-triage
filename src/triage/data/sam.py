"""SAM.gov Get Opportunities client (https://open.gsa.gov/api/get-opportunities-public-api/).

Offline mode reads fixtures/opportunities/*.json and fixtures/attachments/<noticeId>/.
Live mode calls api.sam.gov on a cache miss and writes every response to .cache/,
so a given opportunity costs quota exactly once.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from triage.config import settings
from triage.data.cache import (
    DiskCache,
    MissingKey,
    NotFound,
    OfflineMiss,
    QuotaError,
    SourceUnavailable,
    cache_key,
)
from triage.data.documents import Document, extract_text, to_document

SEARCH_URL = "https://api.sam.gov/opportunities/v2/search"


def _mmddyyyy(d: date) -> str:
    return d.strftime("%m/%d/%Y")


def summarize(opp: dict[str, Any], is_fixture: bool = False) -> dict[str, Any]:
    """The handful of fields an agent needs to decide whether to dig in.

    Fixtures are synthetic, so they never carry a public link, even if an older payload
    (bundled or cached) still has one. Real records keep the uiLink SAM.gov supplied.
    """
    return {
        "noticeId": opp.get("noticeId"),
        "title": opp.get("title"),
        "solicitationNumber": opp.get("solicitationNumber"),
        "agency": opp.get("fullParentPathName"),
        "type": opp.get("type"),
        "postedDate": opp.get("postedDate"),
        "responseDeadLine": opp.get("responseDeadLine"),
        "naicsCode": opp.get("naicsCode"),
        "setAside": opp.get("typeOfSetAsideDescription") or opp.get("typeOfSetAside"),
        "setAsideCode": opp.get("typeOfSetAside"),
        "attachments": len(opp.get("resourceLinks") or []),
        "uiLink": None if is_fixture else opp.get("uiLink"),
        "fixture": is_fixture,
    }


class SamClient:
    def __init__(self) -> None:
        self.fixtures = settings.fixtures_dir
        self.cache = DiskCache(settings.cache_dir / "sam", self.fixtures / "sam")
        self.calls_made = 0

    # ---------- network ----------
    def _get(self, url: str, params: dict[str, Any] | None = None) -> httpx.Response:
        if not settings.live:
            raise OfflineMiss("Offline mode: not in fixtures or cache. Set TRIAGE_MODE=live to fetch.")
        if not settings.sam_api_key:
            raise MissingKey("SAM_API_KEY is not set.")
        # merge, don't replace: SAM.gov's description links already carry ?noticeid=...
        full = httpx.URL(url).copy_merge_params({**(params or {}), "api_key": settings.sam_api_key})
        # httpx error messages include the full URL, which carries the key: raise our own instead,
        # without chaining, so neither the message nor a traceback repeats it
        try:
            resp = httpx.get(full, timeout=60, follow_redirects=True)
        except httpx.HTTPError as exc:
            raise SourceUnavailable(f"SAM.gov could not be reached ({type(exc).__name__})") from None
        self.calls_made += 1
        if resp.status_code == 429:
            raise QuotaError("SAM.gov daily quota reached for this key.")
        if resp.is_error:
            raise SourceUnavailable(f"SAM.gov returned HTTP {resp.status_code}") from None
        return resp

    # ---------- opportunities ----------
    def fixture_ids(self) -> set[str]:
        """Notice IDs of the bundled synthetic opportunities. Call once per collection operation."""
        return {p.stem for p in (self.fixtures / "opportunities").glob("*.json")}

    def local_attachment_count(self, notice_id: str) -> int:
        """Attachment files already on disk (bundled for fixtures, downloaded for real notices)."""
        for d in (self.fixtures / "attachments" / notice_id, settings.cache_dir / "sam" / "attachments" / notice_id):
            if d.exists():
                return len(_attachment_files(d))
        return 0

    def _fixture_opps(self) -> list[dict[str, Any]]:
        folder = self.fixtures / "opportunities"
        cached = settings.cache_dir / "sam" / "opportunities"
        out: dict[str, dict] = {}
        for d in (folder, cached):
            if d.exists():
                for f in sorted(d.glob("*.json")):
                    opp = json.loads(f.read_text())
                    out[opp["noticeId"]] = opp
        return list(out.values())

    def _remember(self, opp: dict[str, Any]) -> None:
        d = settings.cache_dir / "sam" / "opportunities"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{opp['noticeId']}.json").write_text(json.dumps(opp, indent=2))

    def search(
        self,
        keywords: str | None = None,
        naics: str | None = None,
        set_aside: str | None = None,
        days_back: int = 30,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        today = date.today()
        params: dict[str, Any] = {
            "postedFrom": _mmddyyyy(today - timedelta(days=days_back)),
            "postedTo": _mmddyyyy(today),
            "limit": limit,
            "ptype": "o,k,p,r",  # solicitations, combined synopsis, presolicitations, sources sought
        }
        if keywords:
            params["title"] = keywords
        if naics:
            params["ncode"] = naics
        if set_aside:
            params["typeOfSetAside"] = set_aside

        key = cache_key("search", {k: v for k, v in params.items() if k not in {"postedFrom", "postedTo"}} | {"day": str(today)})
        hit = self.cache.get(key)
        if hit is None:
            try:
                hit = self._get(SEARCH_URL, params).json().get("opportunitiesData", [])
                self.cache.put(key, hit)
                for opp in hit:
                    self._remember(opp)
            except QuotaError:
                hit = self._local_search(keywords, naics, set_aside)
        ids = self.fixture_ids()  # local fallback mixes bundled fixtures with cached real records
        return [summarize(o, o.get("noticeId") in ids) for o in hit[:limit]]

    def saved(self) -> list[dict[str, Any]]:
        """Opportunities already on disk (demo fixtures + anything fetched before). No API call.
        Expired notices are dropped, except fixtures, which are demo data."""
        ids = self.fixture_ids()
        out = []
        for opp in self._fixture_opps():
            days = deadline_days(opp)
            is_fixture = opp["noticeId"] in ids
            if is_fixture or days is None or days >= 0:
                row = summarize(opp, is_fixture) | {"daysUntilDeadline": days}
                if is_fixture:  # fixtures list no resourceLinks; their attachments are bundled files
                    row["attachments"] = self.local_attachment_count(opp["noticeId"])
                out.append(row)
        return out

    def _local_search(self, keywords, naics, set_aside) -> list[dict[str, Any]]:
        words = [w.lower() for w in re.findall(r"\w+", keywords or "")]
        results = []
        for opp in self._fixture_opps():
            blob = f"{opp.get('title', '')} {opp.get('description_text', '')}".lower()
            if words and not any(w in blob for w in words):
                continue
            if naics and opp.get("naicsCode") != naics:
                continue
            if set_aside and set_aside.lower() not in str(opp.get("typeOfSetAside", "")).lower():
                continue
            results.append(opp)
        return results

    def get_opportunity(self, notice_id: str) -> dict[str, Any]:
        for opp in self._fixture_opps():
            if opp["noticeId"] == notice_id:
                return opp
        # live lookup; postedFrom/To are required, so use the max one-year window
        today = date.today()
        data = self._get(
            SEARCH_URL,
            {
                "noticeid": notice_id,
                "postedFrom": _mmddyyyy(today - timedelta(days=364)),
                "postedTo": _mmddyyyy(today),
                "limit": 1,
            },
        ).json().get("opportunitiesData", [])
        if not data:
            raise NotFound(f"SAM.gov has no notice {notice_id} posted in the last year")
        self._remember(data[0])
        return data[0]

    # ---------- documents ----------
    def get_documents(self, notice_id: str) -> tuple[list[Document], list[str]]:
        """Description + every attachment, as paragraph-addressable documents.

        Never fails as a whole: a description or attachment that can't be fetched or read is
        skipped and reported in the second return value, so the run continues with what it has.
        """
        opp = self.get_opportunity(notice_id)
        docs: list[Document] = []
        problems: list[str] = []

        desc = opp.get("description_text")
        if desc is None and str(opp.get("description", "")).startswith("http"):
            try:
                desc = self._fetch_description(notice_id, opp["description"])
            except Exception as exc:  # noqa: BLE001
                problems.append(f"description: {type(exc).__name__}: {str(exc)[:120]}")
        if desc:
            docs.append(to_document("desc", "Notice description", desc))

        folder = self._attachment_dir(notice_id)
        if opp.get("resourceLinks"):
            problems += self._download_attachments(opp["resourceLinks"], folder)
        for i, f in enumerate(_attachment_files(folder), 1):
            doc_id = re.sub(r"[^a-z0-9]+", "-", f.stem.lower()).strip("-")[:24] or f"att{i}"
            try:
                doc = to_document(doc_id, f.name, extract_text(f.name, f.read_bytes()))
            except Exception as exc:  # noqa: BLE001 - e.g. a scanned or corrupt PDF
                problems.append(f"{f.name}: could not read ({type(exc).__name__})")
                continue
            if doc.paragraphs:
                docs.append(doc)
            else:
                problems.append(f"{f.name}: no extractable text (possibly a scanned PDF)")
        return docs, problems

    def _attachment_dir(self, notice_id: str) -> Path:
        fixture = self.fixtures / "attachments" / notice_id
        if fixture.exists():
            return fixture
        d = settings.cache_dir / "sam" / "attachments" / notice_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _fetch_description(self, notice_id: str, url: str) -> str:
        key = f"desc-{notice_id}"
        hit = self.cache.get(key)
        if hit is None:
            resp = self._get(url)
            try:
                hit = resp.json().get("description", "")
            except json.JSONDecodeError:
                hit = resp.text
            self.cache.put(key, hit)
        from triage.data.documents import html_to_text

        return html_to_text(hit)

    def _download_attachments(self, links: list[str], folder: Path, max_files: int = 4) -> list[str]:
        """Fetch attachments that aren't on disk yet, up to max_files per call (each costs quota).

        _manifest.json records each link as ok or failed, so a partial download is remembered
        across runs: the next run retries only the failures, and keeps reporting what is
        still missing until it arrives. Returns problems, never raises."""
        mpath = folder / MANIFEST
        try:
            manifest = json.loads(mpath.read_text())
        except (OSError, ValueError):
            # no manifest: a folder that already has files predates tracking; treat it as complete
            manifest = {} if not _attachment_files(folder) else {l: {"status": "ok"} for l in links}
        problems, tried = [], 0
        for i, link in enumerate(links, 1):
            if manifest.get(link, {}).get("status") == "ok":
                continue
            if tried >= max_files:
                manifest.setdefault(link, {"status": "pending"})
                continue
            tried += 1
            try:
                resp = self._get(link)
                disp = resp.headers.get("content-disposition", "")
                m = re.search(r'filename="?([^";]+)', disp)
                name = Path(m.group(1)).name.lstrip("_") if m else f"attachment-{i}.pdf"
                (folder / name).write_bytes(resp.content)
                manifest[link] = {"status": "ok", "file": name}
            except Exception as exc:  # noqa: BLE001
                manifest[link] = {"status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:120]}"}
        mpath.write_text(json.dumps(manifest, indent=1))
        for i, link in enumerate(links, 1):
            st = manifest.get(link, {})
            if st.get("status") == "failed":
                problems.append(f"attachment {i}: {st['error']} (will retry next run)")
            elif st.get("status") == "pending":
                problems.append(f"attachment {i}: not downloaded yet (per-run limit {max_files}; next run continues)")
        return problems


MANIFEST = "_manifest.json"


def _attachment_files(folder: Path) -> list[Path]:
    """Attachment files in a folder, skipping our own bookkeeping files (leading underscore)."""
    return sorted(p for p in folder.glob("*") if p.is_file() and not p.name.startswith("_"))


def deadline_days(opp: dict[str, Any]) -> int | None:
    raw = opp.get("responseDeadLine")
    if not raw:
        return None
    try:
        return (datetime.fromisoformat(str(raw)).date() - date.today()).days
    except ValueError:
        return None
