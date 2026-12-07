"""Fit scorer: applies the capability-fit skill to the extracted requirements."""

from __future__ import annotations

from pathlib import Path

from triage.config import settings
from triage.llm import LLM
from triage.schemas import CompetitiveIntel, FitAssessment, RequirementsExtraction


def load_skill(name: str = "capability-fit") -> str:
    """Skill = instructions (SKILL.md) + the data files it references, loaded as one prompt."""
    folder: Path = settings.skills_dir / name
    parts = [(folder / "SKILL.md").read_text()]
    for f in sorted(folder.glob("*.yaml")):
        parts.append(f"\n## {f.name}\n```yaml\n{f.read_text()}\n```")
    return "\n".join(parts)


async def score(
    llm: LLM, req: RequirementsExtraction, intel: CompetitiveIntel, days_until_deadline: int | None
) -> FitAssessment:
    user = (
        f"Days until response deadline: {days_until_deadline}\n\n"
        f"Extracted requirements:\n{req.model_dump_json(indent=2)}\n\n"
        f"Competitive intel:\n{intel.model_dump_json(indent=2)}\n\n"
        "Apply the skill and submit your assessment."
    )
    result = await llm.structured("fit", settings.fast_model, load_skill(), user, FitAssessment)
    return enforce_rubric(result)


def enforce_rubric(fit: FitAssessment) -> FitAssessment:
    """The rubric's hard rules are applied in code, not left to the model."""
    total = max(0, min(100, sum(d.score for d in fit.dimensions)))
    failed = any(g.status == "fail" for g in fit.gates)
    if failed:
        total = min(total, 20)
        rec = "no_bid"
    elif total >= 70:
        rec = "bid"
    elif total >= 50:
        rec = "bid_with_teaming"
    else:
        rec = "no_bid"
    return fit.model_copy(update={"total_score": total, "recommendation": rec})
