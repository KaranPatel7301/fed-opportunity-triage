"""Fit judge: labels requirement coverage and reference relevance. Code computes the points.

The model sees only verified requirements (citations already checked) and the capability
profile with its ids. It returns labels; rules.check_fit rejects any id it didn't get, and
rules.fit_lines turns the labels into technical_match and past_performance points.
"""

from __future__ import annotations

from triage.config import settings
from triage.llm import LLM
from triage.rules import load_profile, scored_requirements, skill_text
from triage.schemas import FitAssessment, GateResult, RequirementsExtraction, VerifiedIntel


async def judge(
    llm: LLM, req: RequirementsExtraction, intel: VerifiedIntel, gates: list[GateResult]
) -> FitAssessment:
    profile = load_profile()
    assess = "\n".join(f"- {r.id} ({r.category}): {r.text}" for r in scored_requirements(req)) or "(none)"
    other = "\n".join(f"- {r.id} ({r.category}): {r.text}" for r in req.requirements
                      if r not in scored_requirements(req)) or "(none)"
    caps = "\n".join(f"- {c['id']} {c['name']}: {c['evidence']}" for c in profile.get("core_capabilities", []))
    refs = "\n".join(f"- {p['id']} {p['client']} ({p.get('role', '?')}, {p.get('years', '?')}): {p['scope']}"
                      for p in profile.get("past_performance", []))
    gaps = "\n".join(f"- {g}" for g in profile.get("gaps", []))
    decided = "\n".join(f"- gate {g.gate}: {g.status} ({g.reasoning})" for g in gates)
    incumbents = ", ".join(i.name for i in intel.incumbents) or "none found"
    user = (
        f"Scope: {req.scope_summary}\nEvaluation: {req.evaluation_basis or 'not stated'}\n\n"
        f"Requirements to assess (label every one):\n{assess}\n\n"
        f"Other verified requirements (context only):\n{other}\n\n"
        f"Company capabilities:\n{caps}\n\nPast performance references (label every one):\n{refs}\n\n"
        f"Known company gaps:\n{gaps}\n\nAlready decided in code (context only):\n{decided}\n"
        f"Same-work incumbents found: {incumbents}\n\n"
        "Return the labels, the gaps and any teaming suggestions."
    )
    return await llm.structured("judge", settings.strong_model, skill_text(), user, FitAssessment)
