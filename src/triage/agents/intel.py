"""Competitive intel agent: interprets award data and decides whether to search further.

The orchestrator always runs one baseline search (agency + NAICS) in code first, so
every run has the same floor. The agent may add up to three searches of its own.
Its output is then checked in rules.verify_intel: unknown award ids are dropped and
all dollar figures are recomputed from the raw rows.
"""

from __future__ import annotations

import json
from typing import Any

from triage.config import settings
from triage.llm import LLM, McpTools
from triage.schemas import CompetitiveIntel

SYSTEM = """You are a competitive intelligence analyst for a federal contractor. You are given a
new opportunity and the results of a baseline USAspending search (same agency, same NAICS).
Decide which past awards are really the same kind of work, and who the likely incumbents are.

How to work:
- If the baseline already answers the question, submit without searching.
- Otherwise use search_awards with scope keywords. At most 3 extra searches.
- Only name incumbents that appear in award rows, and list their exact Award IDs.
- In comparable_award_ids, list the Award IDs that are the same kind of work as this
  opportunity (scope and size). Code estimates the contract value from exactly those rows,
  so leave out large unrelated awards. Do not compute totals or ranges yourself.
- keywords is a list of short phrases, e.g. ["data platform", "reconciliation"].
- An empty incumbent list is a valid answer.
- Set confidence: high if award descriptions closely match the PWS, moderate if they are
  related work at the same agency, low if the overlap is mostly keywords."""


async def investigate(
    llm: LLM, tools: McpTools, opportunity: dict[str, Any], scope_hint: str, baseline: str
) -> CompetitiveIntel:
    user = (
        f"Opportunity:\n{json.dumps(opportunity, indent=2)}\n\n"
        f"Scope (from the notice): {scope_hint}\n\n"
        f"Baseline search results (agency + NAICS, run by code):\n{baseline}\n\n"
        "Identify likely incumbents, search further only if needed, then submit."
    )
    return await llm.tool_loop(
        "intel", settings.fast_model, SYSTEM, user, tools, ["search_awards"], CompetitiveIntel, max_turns=5
    )
