"""Memo writer: turns the other agents' outputs into a cited bid/no-bid brief."""

from __future__ import annotations

import json
from typing import Any

from triage.agents.grounding import GroundingReport
from triage.config import settings
from triage.llm import LLM
from triage.schemas import BidMemo, CompetitiveIntel, FitAssessment, RequirementsExtraction

SYSTEM = """You write bid/no-bid briefs for a federal capture manager who has five minutes.

Structure the memo in these sections, in order: "Recommendation", "What they're buying",
"Hard constraints", "Fit and gaps", "Competition", "Next steps".

Rules for every claim:
- kind "fact" means the documents or award data say it. A fact must carry at least one
  citation (paragraph id plus a quote copied word for word from that paragraph) or the
  exact award id(s) it comes from.
- kind "judgment" is your assessment (for example, "the reconciliation work plays to our
  strengths"). Judgments may cite evidence but do not have to.
- Never invent numbers, names, dates, or award ids. If the inputs don't say it, leave it out
  or put it in open_questions.
- The recommendation and score must match the fit assessment you are given. Do not override it.
- Plain, direct sentences. No marketing language."""


def _user(
    opportunity: dict[str, Any],
    documents: str,
    req: RequirementsExtraction,
    intel: CompetitiveIntel,
    fit: FitAssessment,
) -> str:
    return (
        f"Opportunity:\n{json.dumps(opportunity, indent=2)}\n\n"
        f"Requirements:\n{req.model_dump_json(indent=2)}\n\n"
        f"Competitive intel:\n{intel.model_dump_json(indent=2)}\n\n"
        f"Fit assessment:\n{fit.model_dump_json(indent=2)}\n\n"
        f"Source documents (cite paragraph ids from here):\n{documents}"
    )


async def write(llm: LLM, opportunity, documents, req, intel, fit) -> BidMemo:
    user = _user(opportunity, documents, req, intel, fit) + "\n\nWrite the memo and submit."
    return await llm.structured("writer", settings.strong_model, SYSTEM, user, BidMemo, max_tokens=6000)


async def revise(llm: LLM, opportunity, documents, req, intel, fit, draft: BidMemo, report: GroundingReport) -> BidMemo:
    problems = "\n".join(f"- [{i.where}] {i.claim!r}: {i.problem}" for i in report.issues)
    user = (
        _user(opportunity, documents, req, intel, fit)
        + f"\n\nYour previous draft:\n{draft.model_dump_json(indent=2)}\n\n"
        + "An automated check could not verify these claims:\n"
        + problems
        + "\n\nFix each one: correct the citation so the quote is copied exactly from the cited "
        + "paragraph, or remove the claim. Keep everything else. Submit the full revised memo."
    )
    return await llm.structured("writer", settings.strong_model, SYSTEM, user, BidMemo, max_tokens=6000)
