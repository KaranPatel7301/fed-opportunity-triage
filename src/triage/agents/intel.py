"""Competitive intel agent: decides what to search on USAspending to find the incumbent."""

from __future__ import annotations

import json
from typing import Any

from triage.config import settings
from triage.llm import LLM, McpTools
from triage.schemas import CompetitiveIntel

SYSTEM = """You are a competitive intelligence analyst for a federal contractor. Given a new
opportunity, find who has done this work for this agency before and what similar contracts
were worth, using the search_awards tool (USAspending data).

How to work:
- Start narrow (same agency + NAICS + 2 or 3 scope keywords), then broaden if you find nothing.
- Run at most 4 searches. Stop early once you have a clear picture.
- Only report incumbents and values that appear in tool results, and include their exact Award IDs.
  If nothing relevant turns up, say so; an empty list is a valid answer.
- In notes, say how confident you are and why (for example, award descriptions that closely
  match the PWS versus loose keyword overlap)."""


async def investigate(llm: LLM, tools: McpTools, opportunity: dict[str, Any], scope_hint: str) -> CompetitiveIntel:
    user = (
        "Opportunity:\n"
        f"{json.dumps(opportunity, indent=2)}\n\n"
        f"Scope (from the notice): {scope_hint}\n\n"
        "Find likely incumbents and comparable award values, then submit."
    )
    return await llm.tool_loop(
        "intel", settings.fast_model, SYSTEM, user, tools, ["search_awards"], CompetitiveIntel, max_turns=6
    )
