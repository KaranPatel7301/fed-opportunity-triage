"""Fit judge: scores only the three dimensions that need judgment, using the skill."""

from __future__ import annotations

from triage.config import settings
from triage.llm import LLM
from triage.rules import skill_text
from triage.schemas import GateResult, ModelScores, RequirementsExtraction, ScoreLine, VerifiedIntel


async def judge(
    llm: LLM,
    req: RequirementsExtraction,
    intel: VerifiedIntel,
    gates: list[GateResult],
    code_lines: list[ScoreLine],
) -> ModelScores:
    decided = "\n".join(f"- gate {g.gate}: {g.status} ({g.reasoning})" for g in gates) + "\n" + "\n".join(
        f"- {l.dimension}: {l.score}/{l.max_score} ({l.reasoning})" for l in code_lines
    )
    user = (
        f"Already decided in code (context only, do not re-score):\n{decided}\n\n"
        f"Extracted requirements:\n{req.model_dump_json(indent=2)}\n\n"
        f"Verified competitive intel:\n{intel.model_dump_json(indent=2)}\n\n"
        "Score technical_match, past_performance and competitive_position."
    )
    return await llm.structured("judge", settings.strong_model, skill_text(), user, ModelScores)
