"""Competitive intel agent: labels award rows; code does everything else.

The orchestrator always runs one baseline search (buying office + NAICS) in code first, so every
run has the same floor of evidence. The agent may run up to MAX_EXTRA_SEARCHES more searches,
counted per actual tool call. It returns a label for each award it looked at. rules.verify_intel
then drops unknown or repeated IDs, groups incumbents by the recipient named in the rows, and
prices only same-work rows with a usable amount.
"""

from __future__ import annotations

import json
from typing import Any

from triage.config import settings
from triage.llm import LLM, McpTools
from triage.schemas import CompetitiveIntel

MAX_EXTRA_SEARCHES = 3

SYSTEM = f"""You are a competitive intelligence analyst for a federal contractor. You get a new
opportunity, its verified scope (requirements already checked against the documents), and the
results of a baseline USAspending search. Label the award rows so code can find incumbents and
estimate the contract value.

How to work:
- Label EVERY award row you see (baseline and your own searches), using only what its row says:
  same_work  = the award description is substantially the work this notice asks for
  adjacent   = related work (same agency or same technology) but a different scope
  unrelated  = different work
  unknown    = the row does not say enough to tell
- Be strict with same_work. Only same_work awards are used to estimate the price, so a large
  award for different work labeled same_work would distort the estimate.
- Unrelated is a real answer; use it. Code reconciles your labels against every row retrieved:
  a row you skip, or label unknown, stays unclassified and widens the score range, so skip
  nothing and use unknown only when the row truly doesn't say.
- One sentence of reason per label, pointing at words in the award description.
- If the baseline already answers the question, submit without searching. Otherwise you may run
  at most {MAX_EXTRA_SEARCHES} more searches; keywords is a list of short phrases.
- Do not name recipients or compute amounts; code reads both from the rows.
- Set confidence: high if same-work descriptions closely match the scope, moderate if the
  overlap is partial, low if you mostly found adjacent or unclear awards."""


async def investigate(
    llm: LLM, tools: McpTools, opportunity: dict[str, Any], scope: str, baseline: str
) -> CompetitiveIntel:
    user = (
        f"Opportunity:\n{json.dumps(opportunity, indent=2)}\n\n"
        f"Verified scope:\n{scope}\n\n"
        f"Baseline search results (buying office + NAICS, run by code):\n{baseline}\n\n"
        "Label the relevant awards, search further only if needed, then submit."
    )
    return await llm.tool_loop(
        "intel", settings.fast_model, SYSTEM, user, tools, ["search_awards"], CompetitiveIntel,
        max_turns=MAX_EXTRA_SEARCHES + 3, max_calls={"search_awards": MAX_EXTRA_SEARCHES},
    )
