"""Deterministic rules engine. No model calls in this file.

Same shape as a reconciliation engine:
  normalize   -> turn raw SAM.gov metadata into typed Facts (the system of record)
  reconcile   -> compare what the model extracted against Facts; log every break
  verify      -> keep only award records USAspending actually returned; recompute
                 every number from the raw rows instead of trusting the model's math
  decide      -> gates, compliance, scale, total and recommendation, all in code

Rule of thumb: if a value exists in structured data, code reads it. The model is
only used where the input is free text or the output is a judgment.
"""

from __future__ import annotations

import json
import re
import statistics
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml

from triage.config import settings
from triage.schemas import (
    Break,
    CompetitiveIntel,
    Decision,
    Facts,
    GateResult,
    ModelScores,
    RequirementsExtraction,
    ScoreLine,
    VerifiedAward,
    VerifiedIncumbent,
    VerifiedIntel,
)

# ---------------------------------------------------------------- reference data

# SAM.gov typeOfSetAside codes -> the certification a bidder needs
SET_ASIDE_CATEGORY = {
    "SBA": "small_business", "SBP": "small_business",
    "8A": "8a", "8AN": "8a",
    "HZC": "hubzone", "HZS": "hubzone",
    "SDVOSBC": "sdvosb", "SDVOSBS": "sdvosb",
    "WOSB": "wosb", "WOSBSS": "wosb",
    "EDWOSB": "edwosb", "EDWOSBSS": "edwosb",
    "VSA": "vosb", "VSS": "vosb",
}  # fmt: skip

# phrases in solicitation text -> the same categories (most specific first)
SET_ASIDE_PHRASES = [
    ("service-disabled", "sdvosb"), ("sdvosb", "sdvosb"),
    ("economically disadvantaged women", "edwosb"), ("edwosb", "edwosb"),
    ("women-owned", "wosb"), ("wosb", "wosb"),
    ("hubzone", "hubzone"),
    ("8(a)", "8a"), ("8a", "8a"),
    ("veteran-owned", "vosb"),
    ("small business", "small_business"),
]  # fmt: skip

FACILITY_ORDER = ["none", "confidential", "secret", "top_secret"]
PERSONNEL_ORDER = ["none", "public_trust", "secret", "top_secret", "ts_sci"]
HOSTING_ORDER = ["none", "fedramp_low", "il2", "fedramp_moderate", "il4", "fedramp_high", "il5", "il6"]

MAX = {"technical_match": 40, "past_performance": 25, "compliance_readiness": 15, "scale_and_value": 10,
       "competitive_position": 10}  # fmt: skip
GATE_FAIL_CAP = 20
MIN_DAYS = 10


def load_profile() -> dict[str, Any]:
    return yaml.safe_load((settings.skills_dir / "capability-fit" / "capability_profile.yaml").read_text())


# ---------------------------------------------------------------- normalize


def toptier_agency(path: str | None) -> str | None:
    """'VETERANS AFFAIRS, DEPARTMENT OF.VETERANS...' -> 'Department of Veterans Affairs'."""
    if not path:
        return None
    first = path.split(".")[0].strip()
    m = re.match(r"^(.*),\s*DEPARTMENT OF$", first, re.I)
    if m:
        return f"Department of {m.group(1).title()}"
    m = re.match(r"^DEPT OF (.*)$", first, re.I)
    if m:
        return f"Department of {m.group(1).title()}"
    return first.title()


def _date(raw: Any) -> str | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(str(raw)).date().isoformat()
    except ValueError:
        m = re.search(r"\d{4}-\d{2}-\d{2}", str(raw))
        return m.group(0) if m else None


def normalize(opp: dict[str, Any], today: date | None = None) -> Facts:
    today = today or date.today()
    code = (opp.get("setAsideCode") or "").strip().upper() or None
    deadline = _date(opp.get("responseDeadLine"))
    return Facts(
        notice_id=opp["noticeId"],
        title=opp.get("title", ""),
        agency_path=opp.get("agency"),
        agency_toptier=toptier_agency(opp.get("agency")),
        set_aside_code=code,
        set_aside_category=SET_ASIDE_CATEGORY.get(code) if code else None,
        naics=opp.get("naicsCode"),
        response_deadline=deadline,
        days_until_deadline=(date.fromisoformat(deadline) - today).days if deadline else None,
        notice_type=opp.get("type"),
    )


def set_aside_from_text(text: str | None) -> str | None:
    t = (text or "").lower()
    for phrase, cat in SET_ASIDE_PHRASES:
        if phrase in t:
            return cat
    return None


# ---------------------------------------------------------------- reconcile


def reconcile(facts: Facts, req: RequirementsExtraction) -> list[Break]:
    """Compare document-derived fields with SAM.gov metadata. Metadata wins; differences are logged."""
    breaks: list[Break] = []
    found_cat = set_aside_from_text(req.set_aside_text)
    if req.set_aside_text and found_cat != facts.set_aside_category:
        breaks.append(Break(stage="reconcile", field="set_aside", system_of_record=facts.set_aside_category,
                            found=f"{req.set_aside_text} ({found_cat})", resolution="needs_review",
                            note="Documents and SAM.gov metadata disagree. Gates use the metadata; confirm with the CO."))
    if req.naics and facts.naics and req.naics.strip() != facts.naics:
        breaks.append(Break(stage="reconcile", field="naics", system_of_record=facts.naics, found=req.naics,
                            resolution="needs_review", note="Gates use the SAM.gov NAICS."))
    found_deadline = _date(req.response_deadline)
    if found_deadline and facts.response_deadline and found_deadline != facts.response_deadline:
        breaks.append(Break(stage="reconcile", field="response_deadline", system_of_record=facts.response_deadline,
                            found=found_deadline, resolution="needs_review",
                            note="Deadline in the documents differs from SAM.gov. Check for an amendment."))
    return breaks


# ---------------------------------------------------------------- verify awards

_AMOUNT = "Award Amount"


def parse_award_rows(tool_history: list[tuple[str, dict, str]]) -> dict[str, dict[str, Any]]:
    """Every award row USAspending actually returned during this run, keyed by Award ID."""
    rows: dict[str, dict[str, Any]] = {}
    for name, _, text in tool_history:
        if name != "search_awards":
            continue
        for chunk in re.split(r"\n(?=\{)", text.strip()):
            try:
                obj = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            for row in obj if isinstance(obj, list) else [obj]:
                if isinstance(row, dict) and row.get("Award ID"):
                    rows[row["Award ID"]] = row
    return rows


def verify_intel(intel: CompetitiveIntel, rows: dict[str, dict[str, Any]]) -> tuple[VerifiedIntel, list[Break]]:
    breaks: list[Break] = []
    incumbents: list[VerifiedIncumbent] = []
    for inc in intel.likely_incumbents:
        awards = []
        for aid in inc.award_ids:
            row = rows.get(aid)
            if row is None:
                breaks.append(Break(stage="enrich", field="award_id", system_of_record=None, found=aid,
                                    resolution="removed", note=f"{inc.name}: award id never returned by USAspending."))
                continue
            awards.append(VerifiedAward(
                award_id=aid, recipient=row.get("Recipient Name", ""), amount_usd=float(row.get(_AMOUNT) or 0),
                start=row.get("Start Date"), end=row.get("End Date"), description=row.get("Description"),
            ))
        if not awards:
            continue
        recipients = {a.recipient for a in awards}
        name = inc.name
        if len(recipients) == 1 and next(iter(recipients)).lower() != inc.name.lower():
            name = next(iter(recipients))  # the award record's recipient name is authoritative
        incumbents.append(VerifiedIncumbent(name=name, awards=awards, total_usd=sum(a.amount_usd for a in awards),
                                            relevance=inc.relevance))
    amounts = sorted(float(r.get(_AMOUNT) or 0) for r in rows.values() if r.get(_AMOUNT))
    return VerifiedIntel(
        incumbents=incumbents,
        comparable_low_usd=amounts[0] if amounts else None,
        comparable_median_usd=statistics.median(amounts) if amounts else None,
        comparable_high_usd=amounts[-1] if amounts else None,
        awards_seen=len(rows),
        confidence=intel.confidence,
        notes=intel.notes,
    ), breaks


# ---------------------------------------------------------------- decide


def _rank(order: list[str], level: str) -> int | None:
    return order.index(level) if level in order else None


def gates(facts: Facts, req: RequirementsExtraction, profile: dict[str, Any]) -> list[GateResult]:
    certs = set(profile.get("certifications", []))
    out: list[GateResult] = []

    cat = facts.set_aside_category
    if facts.set_aside_code and cat is None:
        out.append(GateResult(gate="eligibility", status="unknown",
                              reasoning=f"Unrecognized set-aside code {facts.set_aside_code}."))
    elif cat is None:
        out.append(GateResult(gate="eligibility", status="pass", reasoning="No set-aside (full and open)."))
    else:
        ok = cat in certs
        out.append(GateResult(gate="eligibility", status="pass" if ok else "fail",
                              reasoning=f"Set-aside requires {cat}; company holds {sorted(certs) or 'none'}."))

    registered = [str(n) for n in profile.get("naics_registered", [])]
    if not facts.naics:
        out.append(GateResult(gate="naics", status="unknown", reasoning="No NAICS on the notice."))
    else:
        ok = facts.naics in registered
        out.append(GateResult(gate="naics", status="pass" if ok else "fail",
                              reasoning=f"Notice NAICS {facts.naics} {'is' if ok else 'is not'} in registered list."))

    need_f, have_f = req.facility_clearance_level, profile.get("facility_clearance", "none")
    need_p, have_p = req.personnel_clearance_level, profile.get("max_personnel_clearance", "none")
    if "not_stated" in (need_f, need_p):
        unstated = [n for n, v in (("facility", need_f), ("personnel", need_p)) if v == "not_stated"]
        rf, rp = _rank(FACILITY_ORDER, need_f), _rank(PERSONNEL_ORDER, need_p)
        fail = (rf is not None and rf > _rank(FACILITY_ORDER, have_f)) or (
            rp is not None and rp > _rank(PERSONNEL_ORDER, have_p))
        out.append(GateResult(gate="clearance", status="fail" if fail else "unknown",
                              reasoning=f"{' and '.join(unstated).capitalize()} clearance not stated in the documents."))
    else:
        f_ok = _rank(FACILITY_ORDER, need_f) <= _rank(FACILITY_ORDER, have_f)
        p_ok = _rank(PERSONNEL_ORDER, need_p) <= _rank(PERSONNEL_ORDER, have_p)
        out.append(GateResult(gate="clearance", status="pass" if f_ok and p_ok else "fail",
                              reasoning=f"Needs facility {need_f} / personnel {need_p}; "
                                        f"company has facility {have_f} / personnel {have_p}."))

    d = facts.days_until_deadline
    if d is None:
        out.append(GateResult(gate="timeline", status="unknown", reasoning="No response deadline on the notice."))
    else:
        out.append(GateResult(gate="timeline", status="pass" if d >= MIN_DAYS else "fail",
                              reasoning=f"{d} days until the deadline (minimum {MIN_DAYS})."))
    return out


def compliance_score(req: RequirementsExtraction, profile: dict[str, Any]) -> ScoreLine:
    need, have = req.hosting_level, profile.get("hosting_experience", "none")
    if need in ("none", "not_stated"):
        score, why = 15, "No hosting authorization level required."
    else:
        gap = _rank(HOSTING_ORDER, need) - _rank(HOSTING_ORDER, have)
        score = 15 if gap <= 0 else 6 if gap <= 2 else 2
        why = f"Requires {need}; company has delivered at {have}."
    return ScoreLine(dimension="compliance_readiness", score=score, max_score=15, decided_by="code", reasoning=why)


def scale_score(intel: VerifiedIntel, profile: dict[str, Any]) -> ScoreLine:
    cap = float(profile.get("max_comfortable_contract_value_usd", 0))
    est = intel.comparable_median_usd
    if est is None:
        score, why = 5, "No comparable awards found; value unknown."
    elif est <= cap:
        score, why = 10, f"Median comparable award ${est:,.0f} is within the ${cap:,.0f} comfort limit."
    elif est <= cap * 1.5:
        score, why = 5, f"Median comparable award ${est:,.0f} is above the ${cap:,.0f} comfort limit."
    else:
        score, why = 0, f"Median comparable award ${est:,.0f} is far above the ${cap:,.0f} comfort limit."
    return ScoreLine(dimension="scale_and_value", score=score, max_score=10, decided_by="code", reasoning=why)


def clamp_model_scores(ms: ModelScores) -> tuple[list[ScoreLine], list[Break]]:
    lines, breaks = [], []
    for dim in ("technical_match", "past_performance", "competitive_position"):
        j = getattr(ms, dim)
        s = max(0, min(MAX[dim], j.score))
        if s != j.score:
            breaks.append(Break(stage="score", field=dim, system_of_record=f"0..{MAX[dim]}", found=str(j.score),
                                resolution="auto_corrected", note="Model score outside the rubric range; clamped."))
        lines.append(ScoreLine(dimension=dim, score=s, max_score=MAX[dim], decided_by="model",
                               reasoning=j.reasoning, requirement_ids=j.requirement_ids))
    return lines, breaks


def decide(gate_results: list[GateResult], lines: list[ScoreLine], ms: ModelScores) -> Decision:
    total = sum(l.score for l in lines)
    failed = any(g.status == "fail" for g in gate_results)
    capped = failed and total > GATE_FAIL_CAP
    if failed:
        total, rec = min(total, GATE_FAIL_CAP), "no_bid"
    elif total >= 70:
        rec = "bid"
    elif total >= 50:
        rec = "bid_with_teaming"
    else:
        rec = "no_bid"
    order = ["technical_match", "past_performance", "compliance_readiness", "scale_and_value", "competitive_position"]
    lines = sorted(lines, key=lambda l: order.index(l.dimension))
    return Decision(gates=gate_results, lines=lines, total=total, capped=capped, recommendation=rec,
                    gaps=ms.gaps, teaming_suggestions=ms.teaming_suggestions)


def skill_text() -> str:
    folder: Path = settings.skills_dir / "capability-fit"
    parts = [(folder / "SKILL.md").read_text()]
    for f in sorted(folder.glob("*.yaml")):
        parts.append(f"\n## {f.name}\n```yaml\n{f.read_text()}\n```")
    return "\n".join(parts)
