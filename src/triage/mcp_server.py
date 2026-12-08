"""MCP server exposing federal contracting data as tools.

Run standalone over stdio (works with Claude Desktop or any MCP client):

    python -m triage.mcp_server

The orchestrator launches this same process and talks to it as an MCP client,
so the agents never import the data layer directly. Swapping SAM.gov for an
agency's internal contract system means swapping this server, not the agents.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from mcp.server.mcpserver import MCPServer

from triage.config import settings
from triage.data.cache import redact
from triage.data.sam import SamClient, deadline_days, summarize
from triage.data.usaspending import UsaSpendingClient

# httpx logs every URL at INFO, and SAM.gov puts the API key in the URL. Keep keys out of logs.
logging.getLogger("httpx").setLevel(logging.WARNING)

server = MCPServer(
    name="fed-contracting-data",
    instructions=(
        "Federal contracting data from SAM.gov (open opportunities and their documents) "
        "and USAspending (historical contract awards). Document text is split into "
        "paragraphs with ids like 'pws#p12'; cite those ids when you use the text."
    ),
)

sam = SamClient()
spending = UsaSpendingClient()


_FETCHED: dict[str, Any] = {}


def _fetch(notice_id: str):
    """Documents for a notice. Complete fetches are kept for the life of the server; a fetch with
    problems is not, so the next call retries whatever failed (see SamClient.get_documents)."""
    if notice_id in _FETCHED:
        return _FETCHED[notice_id]
    docs, problems = sam.get_documents(notice_id)
    out = ({d.doc_id: d for d in docs}, tuple(problems))
    if not problems:
        _FETCHED[notice_id] = out
    return out


def _docs(notice_id: str):
    return _fetch(notice_id)[0]


def _err(exc: Exception) -> dict[str, Any]:
    """Error object for a tool result. kind (offline_miss, quota, missing_key, unavailable,
    not_found) lets the caller explain the failure; detail never carries a URL or key."""
    return {"error": type(exc).__name__, "kind": getattr(exc, "kind", None), "detail": redact(str(exc))}


def _keyword_list(keywords: list[str] | str | None) -> list[str] | None:
    """Models sometimes send one phrase, or a JSON list encoded as a string. Normalize both."""
    if isinstance(keywords, str):
        text = keywords.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(k) for k in parsed if str(k).strip()] or None
            except json.JSONDecodeError:
                pass
        return [text] if text else None
    return keywords or None


@server.tool()
def search_opportunities(
    keywords: str | None = None,
    naics: str | None = None,
    set_aside: str | None = None,
    days_back: int = 30,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Search open SAM.gov contract opportunities. keywords match the title. naics is a
    6-digit NAICS code. set_aside is a SAM set-aside code like SBA, 8A, SDVOSBC, WOSB."""
    try:
        return sam.search(keywords, naics, set_aside, days_back, min(limit, 25))
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@server.tool()
def list_saved_opportunities() -> list[dict[str, Any]]:
    """Opportunities already fetched and saved locally (no SAM.gov request). Use this before
    search_opportunities when you only need something already seen."""
    try:
        return sam.saved()
    except Exception as exc:  # noqa: BLE001
        return [_err(exc)]


@server.tool()
def get_opportunity(notice_id: str) -> dict[str, Any]:
    """Metadata for one opportunity: agency, dates, NAICS, set-aside, contacts, place of
    performance, and the list of documents available for read_document."""
    try:
        opp = sam.get_opportunity(notice_id)
        docs, problems = _fetch(notice_id)
    except Exception as exc:  # noqa: BLE001 - a tool returns an error object, it never crashes the client
        return _err(exc)
    # count the attachments actually loaded, so the model never sees "0 attachments" next to a PWS
    return summarize(opp, notice_id in sam.fixture_ids()) | {
        "attachments": sum(1 for doc_id in docs if doc_id != "desc"),
        "daysUntilDeadline": deadline_days(opp),
        "placeOfPerformance": opp.get("placeOfPerformance"),
        "pointOfContact": [
            {k: c.get(k) for k in ("fullName", "title", "email")} for c in opp.get("pointOfContact") or []
        ],
        "documents": [
            {"doc_id": d.doc_id, "title": d.title, "paragraphs": len(d.paragraphs)} for d in docs.values()
        ],
        "documentProblems": list(problems),
    }


@server.tool()
def read_document(notice_id: str, doc_id: str, start: int = 1, max_paragraphs: int = 150) -> str:
    """Read one page of an opportunity document as numbered paragraphs ([doc#pN] text). The
    first line gives the paragraph range and total; if more remains, the last line is
    "[doc#more] next start=N". Call again with that start to keep reading."""
    try:
        doc = _docs(notice_id)[doc_id]
    except Exception:  # noqa: BLE001
        return json.dumps({"error": "unknown doc_id", "available": list(_docs(notice_id))})
    return doc.render(start=start, max_paragraphs=max_paragraphs)


@server.tool()
def search_awards(
    keywords: list[str] | str | None = None,
    agency: str | None = None,
    subagency: str | None = None,
    naics: str | None = None,
    years_back: int = 5,
    limit: int = 10,
    as_of: str | None = None,
) -> list[dict[str, Any]]:
    """Search past federal contract awards on USAspending, largest first. agency is the
    top-tier awarding agency (e.g. 'Department of Defense'); subagency narrows to the buying
    office (e.g. 'Department of the Navy'). keywords is a list of short phrases. Use this to
    find likely incumbents and typical contract values for similar work. as_of (YYYY-MM-DD)
    ends the search window on that date; the orchestrator sets it when a run is pinned."""
    keywords = _keyword_list(keywords)
    try:
        return spending.search_awards(keywords, agency, naics, years_back, min(limit, 25), subagency, as_of)
    except Exception as exc:  # noqa: BLE001 - quota, network, bad response: an error object, never a crash
        return [_err(exc)]


@server.resource("triage://capability-profile", description="The bidding company's capability profile")
def capability_profile() -> str:
    return (settings.skills_dir / "capability-fit" / "capability_profile.yaml").read_text()


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
