"""Typed contracts between stages.

Two kinds of model here:
- Model outputs (RequirementsExtraction, CompetitiveIntel, FitAssessment): what Claude
  returns, validated by Pydantic before anything downstream sees it. ModelScores is legacy
  (schema 1) and Narrative is written by code (rules.build_narrative).
- Code outputs (Facts, Decision, Break, ...): computed deterministically by
  rules.py. Nothing in these comes from a model without being checked first.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

FacilityLevel = Literal["none", "confidential", "secret", "top_secret", "not_stated"]
PersonnelLevel = Literal["none", "public_trust", "secret", "top_secret", "ts_sci", "not_stated"]
HostingLevel = Literal[
    "none", "fedramp_low", "fedramp_moderate", "fedramp_high", "il2", "il4", "il5", "il6", "not_stated"
]
Recommendation = Literal["bid", "bid_with_teaming", "no_bid", "needs_review"]
DecidedBy = Literal["code", "model", "model_labels"]  # model_labels: Claude labeled, code computed the points


class Citation(BaseModel):
    paragraph_id: str = Field(description="Paragraph id exactly as shown, e.g. 'pws#p7'")
    quote: str = Field(description="Short verbatim clause (under 30 words) copied from that paragraph")


# =================== model outputs ===================


class Requirement(BaseModel):
    id: str = Field(description="R1, R2, ...")
    category: Literal["technical", "security", "personnel", "eligibility", "schedule", "evaluation", "other"]
    text: str = Field(description="The requirement in one plain sentence")
    citations: list[Citation] = Field(min_length=1)


class RequirementsExtraction(BaseModel):
    scope_summary: str = Field(description="Two or three sentences on what the government is buying")
    set_aside_text: str | None = Field(description="Set-aside exactly as the documents state it, or null")
    naics: str | None = Field(description="6-digit NAICS code if the documents state one")
    response_deadline: str | None = Field(description="Response deadline as YYYY-MM-DD if stated")
    facility_clearance_level: FacilityLevel
    facility_clearance_evidence: Citation | None = Field(
        default=None, description="The clause that states the facility clearance level (or says none is "
                                  "required). Null only when not_stated.")
    personnel_clearance_level: PersonnelLevel = Field(
        description="Highest personnel level required. Tier 1/2 or public trust investigations = public_trust"
    )
    personnel_clearance_evidence: Citation | None = Field(
        default=None, description="The clause that states the personnel clearance or investigation level. "
                                  "Null only when not_stated.")
    hosting_level: HostingLevel = Field(description="Required cloud authorization level, if any")
    hosting_evidence: Citation | None = Field(
        default=None, description="The clause that states the hosting authorization (FedRAMP or impact level), "
                                  "or says none is required. Null only when not_stated.")
    evaluation_basis: str | None = Field(description="e.g. LPTA or best value, plus what matters most")
    requirements: list[Requirement]
    ambiguities: list[str] = Field(default_factory=list, description="Things to ask the contracting officer")


AwardLabel = Literal["same_work", "adjacent", "unrelated", "unknown"]


class AwardCandidate(BaseModel):
    award_id: str = Field(description="Exact Award ID from a search_awards row")
    label: AwardLabel = Field(
        description="same_work: the award description is substantially the work this notice asks for; "
                    "adjacent: related work at the same agency, not the same scope; unrelated; "
                    "unknown: not enough in the row to tell")
    reason: str = Field(description="One sentence citing what in the award description supports the label")


class CompetitiveIntel(BaseModel):
    """The model labels award rows. Code decides incumbents, totals and the price sample from the labels."""

    candidates: list[AwardCandidate]
    searches_run: list[str] = Field(description="Short description of each search you ran")
    confidence: Literal["high", "moderate", "low"]
    notes: str


class Judgment(BaseModel):
    score: int
    requirement_ids: list[str] = Field(default_factory=list)
    reasoning: str = Field(description="One or two sentences")


Coverage = Literal["covered", "partial", "not_covered"]


class RequirementCoverage(BaseModel):
    requirement_id: str = Field(description="Id from 'Requirements to assess', e.g. R2")
    coverage: Coverage = Field(description="covered: a listed capability does this work with evidence; "
                                           "partial: overlaps but misses part of it; not_covered: no listed capability")
    capability_id: str | None = Field(description="Profile capability id (C1, C2, ...) behind covered or partial; "
                                                  "null when not_covered")
    reason: str = Field(description="One sentence")


class ReferenceRelevance(BaseModel):
    reference_id: str = Field(description="Profile past performance id (P1, P2, ...)")
    relevance: Literal["same_work", "related", "unrelated"] = Field(
        description="same_work: substantially the work this notice asks for; related: overlapping technology "
                    "or domain; unrelated")
    requirement_ids: list[str] = Field(default_factory=list, description="Requirements this reference speaks to")
    reason: str = Field(description="One sentence")


class FitAssessment(BaseModel):
    """Labels only. rules.fit_lines turns them into points, so the same labels always give the
    same score."""

    coverage: list[RequirementCoverage]
    references: list[ReferenceRelevance]
    gaps: list[str] = Field(description="Plainly named gaps, one short sentence each")
    teaming_suggestions: list[str] = Field(default_factory=list)


class ModelScores(BaseModel):
    """Legacy (schema_version 1): the model picked the three judgment scores directly. Kept only
    so results saved before classify-then-score still load."""

    technical_match: Judgment = Field(description="0 to 40")
    past_performance: Judgment = Field(description="0 to 25")
    competitive_position: Judgment = Field(description="0 to 10")
    gaps: list[str]
    teaming_suggestions: list[str] = Field(default_factory=list)


class Claim(BaseModel):
    text: str
    kind: Literal["fact", "judgment"] = Field(
        description="fact = the documents or award data say it; judgment = your assessment"
    )
    citations: list[Citation] = Field(default_factory=list)
    award_ids: list[str] = Field(default_factory=list)


class Narrative(BaseModel):
    """The only free text in the brief. Tables, gates and scores are rendered by code."""

    headline: str = Field(description="One line: the recommendation you were given and the main reason")
    scope: list[Claim] = Field(description="What the government is buying, 3 to 5 claims")
    fit: list[Claim] = Field(description="Why we fit and where we fall short, 3 to 5 claims")
    competition: list[Claim] = Field(description="Incumbents and our angle, 1 to 3 claims")
    next_steps: list[str]
    open_questions: list[str]


class ScreenDecision(BaseModel):
    notice_id: str
    priority: Literal["deep_triage", "skip"]
    reason: str


class ScreenResult(BaseModel):
    decisions: list[ScreenDecision]


# =================== code outputs ===================


class Facts(BaseModel):
    """SAM.gov structured metadata, normalized. This is the system of record."""

    notice_id: str
    title: str
    agency_path: str | None
    agency_toptier: str | None
    agency_subtier: str | None  # the buying office, e.g. Department of the Navy
    set_aside_code: str | None
    set_aside_category: str | None  # small_business, 8a, sdvosb, ... or None for full and open
    naics: str | None
    response_deadline: str | None  # YYYY-MM-DD
    days_until_deadline: int | None
    notice_type: str | None


class Break(BaseModel):
    """A disagreement between two sources, or an output that failed a check. Same idea as a recon break."""

    stage: str
    field: str
    system_of_record: str | None
    found: str | None
    resolution: Literal["auto_corrected", "removed", "needs_review"]
    note: str


class VerifiedAward(BaseModel):
    award_id: str
    recipient: str  # from the USAspending row, never from the model
    amount_usd: float | None  # None when the row has no usable amount
    start: str | None
    end: str | None
    description: str | None
    label: AwardLabel = "unknown"
    reason: str = ""
    omitted: bool = False  # retrieved, but the intel step returned no label for it


class VerifiedIncumbent(BaseModel):
    name: str  # authoritative recipient name from the award rows
    awards: list[VerifiedAward]
    total_usd: float  # sum of usable amounts, computed in code
    relevance: str
    label: AwardLabel = "same_work"


class PricePoint(BaseModel):
    award_id: str
    recipient: str
    amount_usd: float


class VerifiedIntel(BaseModel):
    # every retrieved award id lands in exactly one of these four groups, by recipient
    incumbents: list[VerifiedIncumbent]  # recipients of same-work awards
    adjacent: list[VerifiedIncumbent] = Field(default_factory=list)  # adjacent work: shown, never priced
    unrelated: list[VerifiedIncumbent] = Field(default_factory=list)
    unclassified: list[VerifiedIncumbent] = Field(default_factory=list)  # labeled unknown or never labeled:
    # could be competitors, so competition and value are scored as a range until someone classifies them
    price_sample: list[PricePoint] = Field(default_factory=list)  # exactly the rows behind the estimate
    comparable_low_usd: float | None
    comparable_median_usd: float | None
    comparable_high_usd: float | None
    awards_seen: int  # unique rows USAspending returned in this run
    searches_ok: int = 0  # award searches that answered (an empty answer counts: it means no awards)
    searches_failed: int = 0  # award searches that errored (the data source failed: nothing is known)
    confidence: str
    notes: str


class GateResult(BaseModel):
    gate: Literal["eligibility", "naics", "clearance", "timeline"]
    status: Literal["pass", "fail", "unknown"]
    reasoning: str
    decided_by: DecidedBy = "code"
    # evidence for the UI: what the notice requires, what the company has, and where that came from
    requires: str | None = None
    company: str | None = None
    sam_field: str | None = None  # structured SAM.gov field that decided it, e.g. typeOfSetAside
    sam_value: str | None = None
    citations: list[Citation] = Field(default_factory=list)  # document paragraphs that decided it


class ScoreLine(BaseModel):
    dimension: str
    score: int
    max_score: int
    decided_by: DecidedBy
    reasoning: str
    requirement_ids: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)  # source clauses behind a code-decided line
    award_ids: list[str] = Field(default_factory=list)  # USAspending awards behind the line
    profile_ids: list[str] = Field(default_factory=list)  # capability / past performance ids behind the line
    known: bool = True  # False: score is a lower bound and upper the upper bound; the decision uses both
    upper: int | None = None  # upper bound when not known (None: max_score)


class Decision(BaseModel):
    gates: list[GateResult]
    lines: list[ScoreLine]
    total: int  # lower bound: unknown inputs counted as 0
    total_max: int | None = None  # upper bound: unknown inputs at full marks (equal to total when all known)
    capped: bool
    recommendation: Recommendation
    borderline: bool = False  # total within BORDERLINE points of a threshold: model judgment could flip it
    missing: list[str] = Field(default_factory=list)  # model dimensions that could not be produced
    open_items: list[str] = Field(default_factory=list)  # why the outcome is needs_review, in plain words
    gaps: list[str]
    teaming_suggestions: list[str]


class Audit(BaseModel):
    input_hash: str  # notice metadata + documents
    awards_hash: str = ""  # every award row retrieved during the run
    profile_hash: str = ""  # bidder profile + skill text the judge saw
    as_of: str | None = None  # pinned "today", if any
    award_source: str = ""  # auto | fixtures, and live | offline
    prompt_version: str
    models: dict[str, str]
    cache_hits: list[str]
    decided_by_code: int
    decided_by_model: int
    extra: dict[str, Any] = Field(default_factory=dict)
