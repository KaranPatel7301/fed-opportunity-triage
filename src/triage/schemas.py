"""Typed contracts between agents.

Every agent returns one of these models via a forced tool call, so outputs are
validated before the next agent sees them. Facts carry citations (paragraph id
+ verbatim quote) or award ids, which the grounding check verifies in code.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    paragraph_id: str = Field(description="Paragraph id exactly as shown, e.g. 'pws#p7'")
    quote: str = Field(description="Short verbatim excerpt (under 30 words) copied from that paragraph")


# ---------- requirements extractor ----------
class Requirement(BaseModel):
    id: str = Field(description="R1, R2, ...")
    category: Literal["technical", "security", "personnel", "eligibility", "schedule", "evaluation", "other"]
    text: str = Field(description="The requirement in one plain sentence")
    citations: list[Citation] = Field(min_length=1)


class RequirementsExtraction(BaseModel):
    scope_summary: str = Field(description="Two or three sentences on what the government is buying")
    set_aside: str | None
    naics: str | None
    facility_clearance: str = Field(description="Required facility clearance, or 'none'")
    personnel_clearance: str = Field(description="Highest personnel clearance or investigation tier required, or 'none'")
    hosting_compliance: str | None = Field(description="e.g. FedRAMP High, IL5, or null if not stated")
    period_of_performance: str | None
    response_deadline: str | None
    evaluation_basis: str | None = Field(description="e.g. LPTA or best value, plus what matters most")
    requirements: list[Requirement]
    ambiguities: list[str] = Field(default_factory=list, description="Things a capture manager should ask the CO about")


# ---------- competitive intel ----------
class Incumbent(BaseModel):
    name: str
    award_ids: list[str] = Field(min_length=1)
    total_value_usd: float
    relevance: str = Field(description="Why this award relates to the opportunity")


class CompetitiveIntel(BaseModel):
    likely_incumbents: list[Incumbent]
    comparable_award_low_usd: float | None = Field(description="Smallest comparable award value found")
    comparable_award_high_usd: float | None = Field(description="Largest comparable award value found")
    searches_run: list[str] = Field(description="Short description of each search you ran")
    notes: str


# ---------- fit scorer ----------
class GateResult(BaseModel):
    gate: Literal["eligibility", "naics", "clearance", "timeline"]
    status: Literal["pass", "fail", "unknown"]
    reasoning: str
    requirement_ids: list[str] = Field(default_factory=list)


class DimensionScore(BaseModel):
    dimension: Literal["technical_match", "past_performance", "compliance_readiness", "scale_and_value", "competitive_position"]
    score: int
    max_score: int
    requirement_ids: list[str] = Field(default_factory=list)
    reasoning: str


Recommendation = Literal["bid", "bid_with_teaming", "no_bid"]


class FitAssessment(BaseModel):
    gates: list[GateResult]
    dimensions: list[DimensionScore]
    total_score: int = Field(ge=0, le=100)
    recommendation: Recommendation
    gaps: list[str]
    teaming_suggestions: list[str] = Field(default_factory=list)


# ---------- memo writer ----------
class Claim(BaseModel):
    text: str
    kind: Literal["fact", "judgment"] = Field(
        description="fact = something the documents or award data state; judgment = your assessment"
    )
    citations: list[Citation] = Field(default_factory=list)
    award_ids: list[str] = Field(default_factory=list)


class MemoSection(BaseModel):
    title: str
    claims: list[Claim]


class BidMemo(BaseModel):
    headline: str = Field(description="One line: recommendation and the main reason")
    recommendation: Recommendation
    score: int
    sections: list[MemoSection]
    open_questions: list[str]


# ---------- screening (batch mode) ----------
class ScreenDecision(BaseModel):
    notice_id: str
    priority: Literal["deep_triage", "skip"]
    reason: str


class ScreenResult(BaseModel):
    decisions: list[ScreenDecision]
