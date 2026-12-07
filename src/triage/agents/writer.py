"""Narrative writer. Code renders the gates, scores, constraints and incumbent table;
this agent writes only the parts that need prose, and every fact must be cited."""

from __future__ import annotations

from triage.agents.grounding import GroundingReport
from triage.config import settings
from triage.llm import LLM
from triage.schemas import Decision, Facts, Narrative, RequirementsExtraction, VerifiedIntel

SYSTEM = """You write the narrative parts of a bid/no-bid brief for a federal capture manager.
The gates, score table, hard constraints and incumbent table are rendered separately by code,
so do not repeat numbers from them. Write:
- headline: one line stating the recommendation you are given and the main reason.
- scope: what the government is buying (3 to 5 claims).
- fit: why the company fits and where it falls short (3 to 5 claims).
- competition: who holds related work and the company's angle (1 to 3 claims).
- next_steps and open_questions: short, specific, actionable.

Rules for every claim:
- kind "fact" means the documents or award data say it. A fact carries at least one citation
  (paragraph id plus a quote copied word for word from that paragraph) or exact award id(s).
- kind "judgment" is your assessment and may stand without citations.
- Never invent numbers, names, dates or award ids. If the inputs don't say it, leave it out
  or put it in open_questions.
- The recommendation is decided. Do not argue with it or restate a different one.
- Plain, direct sentences. No marketing language."""


def _user(facts: Facts, documents: str, req: RequirementsExtraction, intel: VerifiedIntel, d: Decision) -> str:
    return (
        f"Facts (SAM.gov):\n{facts.model_dump_json(indent=2)}\n\n"
        f"Decision (final, from code):\n{d.model_dump_json(indent=2)}\n\n"
        f"Requirements:\n{req.model_dump_json(indent=2)}\n\n"
        f"Verified competitive intel:\n{intel.model_dump_json(indent=2)}\n\n"
        f"Source documents (cite paragraph ids from here):\n{documents}"
    )


async def write(llm: LLM, facts, documents, req, intel, decision) -> Narrative:
    user = _user(facts, documents, req, intel, decision) + "\n\nWrite the narrative."
    return await llm.structured("writer", settings.strong_model, SYSTEM, user, Narrative)


async def revise(llm: LLM, facts, documents, req, intel, decision, draft: Narrative, report: GroundingReport) -> Narrative:
    problems = "\n".join(f"- [{i.where}] {i.claim!r}: {i.problem}" for i in report.issues)
    user = (
        _user(facts, documents, req, intel, decision)
        + f"\n\nYour previous draft:\n{draft.model_dump_json(indent=2)}\n\n"
        + f"An automated check could not verify these claims:\n{problems}\n\n"
        + "Fix each one: copy the quote exactly from the cited paragraph, or remove the claim. "
        + "Keep everything else. Return the full revised narrative."
    )
    return await llm.structured("writer", settings.strong_model, SYSTEM, user, Narrative, cache=False)
