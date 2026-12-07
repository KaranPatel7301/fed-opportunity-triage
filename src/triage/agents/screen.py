"""Screener: cheap first pass over search results so deep triage only runs where it matters."""

from __future__ import annotations

import json
from typing import Any

from triage.agents.fit import load_skill
from triage.config import settings
from triage.llm import LLM
from triage.schemas import ScreenResult

SYSTEM = """You do a fast first-pass screen of federal opportunities for a capture team, using
only the one-line metadata given. Mark "deep_triage" if the opportunity could plausibly fit the
company below, and "skip" if a hard gate obviously fails (wrong set-aside, wrong NAICS family,
clearances the company lacks, deadline too close) or the work is clearly outside its capabilities.
When unsure, choose deep_triage. One short reason each.

""" + load_skill()


async def screen(llm: LLM, summaries: list[dict[str, Any]]) -> ScreenResult:
    user = f"Opportunities:\n{json.dumps(summaries, indent=2)}\n\nScreen each one and submit."
    return await llm.structured("screener", settings.fast_model, SYSTEM, user, ScreenResult)
