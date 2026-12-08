"""Requirements extractor: solicitation documents in, typed requirements out."""

from __future__ import annotations

import json
from typing import Any

from triage.config import settings
from triage.llm import LLM
from triage.schemas import RequirementsExtraction

SYSTEM = """You read federal solicitation documents (notice text, PWS/SOW, instructions) for a
government contractor's capture team and extract what the government is actually asking for.

Rules:
- Use only the documents provided. If something is not stated, use "none" or null. Never guess.
- Every requirement cites at least one paragraph id exactly as shown (like "pws#p7") with a short
  quote copied word for word from that paragraph. Do not paraphrase inside quotes.
- Report hard constraints as the documents state them. Code compares them against SAM.gov
  metadata afterwards, so copy what the text says even if it looks inconsistent.
- Clearance and hosting levels use fixed values. Pick "not_stated" when the documents are
  silent; pick "none" only when they say none is required. Tier 1 or Tier 2 investigations
  and public trust positions are "public_trust".
- For each of the three levels, give the one clause that states it (paragraph id plus the
  clause copied exactly, under 30 words). Code checks that the clause is in that paragraph and
  names that level; if it doesn't, the level is treated as not stated. Leave the evidence null
  only for not_stated.
- If the documents include a NOTE that some paragraphs were not read, anything that might be
  stated there is unknown; say so in ambiguities rather than guessing.
- Keep requirement text to one plain sentence each. Merge duplicates.
- List genuine ambiguities a capture manager would want to ask the contracting officer about."""


async def extract(llm: LLM, opportunity: dict[str, Any], documents: str) -> RequirementsExtraction:
    user = (
        "Opportunity metadata from SAM.gov:\n"
        f"{json.dumps(opportunity, indent=2)}\n\n"
        "Documents:\n"
        f"{documents}\n\n"
        "Extract the requirements and submit."
    )
    return await llm.structured("extractor", settings.fast_model, SYSTEM, user, RequirementsExtraction)
