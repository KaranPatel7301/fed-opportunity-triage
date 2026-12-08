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
    Citation,
    Claim,
    Narrative,
    PricePoint,
    CompetitiveIntel,
    Decision,
    Facts,
    GateResult,
    ModelScores,
    RequirementsExtraction,
    ScoreLine,
    ScreenDecision,
    ScreenResult,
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
UNCLASSIFIED = {"none", "public_trust"}
HOSTING_ORDER = ["none", "fedramp_low", "il2", "fedramp_moderate", "il4", "fedramp_high", "il5", "il6"]

MAX = {"technical_match": 40, "past_performance": 25, "compliance_readiness": 15, "scale_and_value": 10,
       "competitive_position": 10}  # fmt: skip
GATE_FAIL_CAP = 20
MIN_DAYS = 10
THRESHOLDS = (50, 70)  # bid_with_teaming, bid
BORDERLINE = 3         # points either side of a threshold


def load_profile() -> dict[str, Any]:
    return yaml.safe_load((settings.skills_dir / "capability-fit" / "capability_profile.yaml").read_text())


# ---------------------------------------------------------------- normalize


_SMALL = {"of", "the", "and", "for", "on", "in"}


def _title(s: str) -> str:
    s = re.sub(r"\s*\([^)]*\)", "", s)  # drop "(NGA)"-style acronyms
    words = s.lower().split()
    cap = lambda w: "-".join(p.capitalize() for p in w.split("-"))  # noqa: E731
    return " ".join(w if (i and w in _SMALL) else cap(w) for i, w in enumerate(words))


def _agency_name(segment: str) -> str:
    seg = segment.strip()
    m = re.match(r"^(.*),\s*DEPARTMENT OF$", seg, re.I)
    if m:
        return f"Department of {_title(m.group(1))}"
    m = re.match(r"^DEPT\.? OF (.*)$", seg, re.I)
    if m:
        return _title(f"Department of {m.group(1)}")
    return _title(seg)


def toptier_agency(path: str | None) -> str | None:
    """'VETERANS AFFAIRS, DEPARTMENT OF.VETERANS...' -> 'Department of Veterans Affairs'."""
    return _agency_name(path.split(".")[0]) if path else None


def subtier_agency(path: str | None) -> str | None:
    """'DEPT OF DEFENSE.DEPT OF THE NAVY.NAVSEA' -> 'Department of the Navy'. None if same as toptier."""
    if not path or "." not in path:
        return None
    sub = _agency_name(path.split(".")[1])
    return None if sub == toptier_agency(path) else sub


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
    desc = str(opp.get("setAside") or "").lower()
    if code in {"NONE", "NA", "N/A", "NO SET ASIDE USED", "NO SET ASIDE USED."} or "no set aside" in desc \
            or "no set-aside" in desc:
        code = None  # SAM.gov spells "full and open" several ways; all mean no set-aside
    deadline = _date(opp.get("responseDeadLine"))
    return Facts(
        notice_id=opp["noticeId"],
        title=opp.get("title", ""),
        agency_path=opp.get("agency"),
        agency_toptier=toptier_agency(opp.get("agency")),
        agency_subtier=subtier_agency(opp.get("agency")),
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


def _amount(row: dict[str, Any]) -> float | None:
    """Usable award amount, or None (missing, zero, negative or not a number)."""
    try:
        v = float(row.get(_AMOUNT))
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def _group(awards: list[VerifiedAward], label: str) -> list[VerifiedIncumbent]:
    by: dict[str, list[VerifiedAward]] = {}
    for a in awards:
        by.setdefault(a.recipient or "unknown recipient", []).append(a)
    out = [VerifiedIncumbent(name=name, awards=aw, label=label,
                             total_usd=sum(a.amount_usd or 0 for a in aw),
                             relevance=" ".join(dict.fromkeys(a.reason for a in aw if a.reason)))
           for name, aw in by.items()]
    return sorted(out, key=lambda i: i.total_usd, reverse=True)


def verify_intel(intel: CompetitiveIntel, rows: dict[str, dict[str, Any]]) -> tuple[VerifiedIntel, list[Break]]:
    """Check every labeled award against the rows USAspending returned, then build everything in code.

    - unknown or repeated award IDs are dropped (logged)
    - incumbents = recipients of same_work awards, grouped by the row's recipient name
    - price sample = unique same_work rows with a usable amount; nothing else is priced
    - an empty price sample stays empty: the value is unknown, not estimated
    """
    breaks: list[Break] = []
    verified: list[VerifiedAward] = []
    seen: set[str] = set()
    for c in intel.candidates:
        if c.award_id in seen:
            breaks.append(Break(stage="enrich", field="award_id", system_of_record=None, found=c.award_id,
                                resolution="removed", note="Repeated award id; the first label was kept."))
            continue
        seen.add(c.award_id)
        row = rows.get(c.award_id)
        if row is None:
            breaks.append(Break(stage="enrich", field="award_id", system_of_record=None, found=c.award_id,
                                resolution="removed", note="Award id never returned by USAspending."))
            continue
        verified.append(VerifiedAward(
            award_id=c.award_id, recipient=row.get("Recipient Name") or "", amount_usd=_amount(row),
            start=row.get("Start Date"), end=row.get("End Date"), description=row.get("Description"),
            label=c.label, reason=c.reason))

    same = [a for a in verified if a.label == "same_work"]
    for a in same:
        if a.amount_usd is None:
            breaks.append(Break(stage="enrich", field="price_sample", system_of_record=None, found=a.award_id,
                                resolution="removed", note="Same-work award has no usable amount; not priced."))
    sample = [PricePoint(award_id=a.award_id, recipient=a.recipient, amount_usd=a.amount_usd)
              for a in same if a.amount_usd is not None]
    amounts = sorted(p.amount_usd for p in sample)
    return VerifiedIntel(
        incumbents=_group(same, "same_work"),
        adjacent=_group([a for a in verified if a.label == "adjacent"], "adjacent"),
        leads=_group([a for a in verified if a.label == "unknown"], "unknown"),
        price_sample=sample,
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
    held = ", ".join(sorted(certs)) or "no certifications"
    sa = {"sam_field": "typeOfSetAside", "sam_value": facts.set_aside_code or "none", "company": held}
    if facts.set_aside_code and cat is None:
        out.append(GateResult(gate="eligibility", status="unknown", requires=f"set-aside code {facts.set_aside_code}",
                              reasoning=f"Unrecognized set-aside code {facts.set_aside_code}.", **sa))
    elif cat is None:
        out.append(GateResult(gate="eligibility", status="pass", requires="no set-aside (full and open)",
                              reasoning="No set-aside (full and open).", **sa))
    else:
        ok = cat in certs
        out.append(GateResult(gate="eligibility", status="pass" if ok else "fail", requires=f"{cat} set-aside",
                              reasoning=f"Set-aside requires {cat}; company holds {held}.", **sa))

    registered = [str(n) for n in profile.get("naics_registered", [])]
    nc = {"sam_field": "naicsCode", "sam_value": facts.naics or "none",
          "company": "registered under " + ", ".join(registered)}
    if not facts.naics:
        out.append(GateResult(gate="naics", status="unknown", reasoning="No NAICS on the notice.", **nc))
    else:
        ok = facts.naics in registered
        out.append(GateResult(gate="naics", status="pass" if ok else "fail", requires=f"NAICS {facts.naics}",
                              reasoning=f"Notice NAICS {facts.naics} {'is' if ok else 'is not'} in registered list.",
                              **nc))

    need_f, have_f = req.facility_clearance_level, profile.get("facility_clearance", "none")
    need_p, have_p = req.personnel_clearance_level, profile.get("max_personnel_clearance", "none")
    inferred = ""
    if need_f == "not_stated" and need_p in UNCLASSIFIED:
        # Missing-data rule: a facility clearance only exists to cover classified access. If the
        # verified personnel level is unclassified, an unstated facility level means none.
        need_f, inferred = "none", " Facility level not stated; none needed because personnel access is unclassified."
    clr_cites = [c for c in (req.facility_clearance_evidence, req.personnel_clearance_evidence) if c]
    cl = {"requires": f"facility {need_f.replace('_', ' ')}, personnel {need_p.replace('_', ' ')}",
          "company": f"facility {have_f.replace('_', ' ')}, personnel up to {have_p.replace('_', ' ')}",
          "citations": clr_cites}
    if "not_stated" in (need_f, need_p):
        unstated = [n for n, v in (("facility", need_f), ("personnel", need_p)) if v == "not_stated"]
        rf, rp = _rank(FACILITY_ORDER, need_f), _rank(PERSONNEL_ORDER, need_p)
        fail = (rf is not None and rf > _rank(FACILITY_ORDER, have_f)) or (
            rp is not None and rp > _rank(PERSONNEL_ORDER, have_p))
        out.append(GateResult(gate="clearance", status="fail" if fail else "unknown",
                              reasoning=f"{' and '.join(unstated).capitalize()} clearance not stated in the documents.",
                              **cl))
    else:
        f_ok = _rank(FACILITY_ORDER, need_f) <= _rank(FACILITY_ORDER, have_f)
        p_ok = _rank(PERSONNEL_ORDER, need_p) <= _rank(PERSONNEL_ORDER, have_p)
        out.append(GateResult(gate="clearance", status="pass" if f_ok and p_ok else "fail",
                              reasoning=f"Needs facility {need_f} / personnel {need_p}; "
                                        f"company has facility {have_f} / personnel {have_p}.{inferred}", **cl))

    d = facts.days_until_deadline
    tl = {"sam_field": "responseDeadLine", "sam_value": facts.response_deadline or "none",
          "requires": f"at least {MIN_DAYS} days to respond"}
    if d is None:
        out.append(GateResult(gate="timeline", status="unknown", reasoning="No response deadline on the notice.", **tl))
    else:
        out.append(GateResult(gate="timeline", status="pass" if d >= MIN_DAYS else "fail", company=f"{d} days left",
                              reasoning=f"{d} days until the deadline (minimum {MIN_DAYS}).", **tl))
    return out


def compliance_score(req: RequirementsExtraction, profile: dict[str, Any]) -> ScoreLine:
    need, have = req.hosting_level, profile.get("hosting_experience", "none")
    cites = [req.hosting_evidence] if req.hosting_evidence else []
    if need == "not_stated":
        return ScoreLine(dimension="compliance_readiness", score=0, max_score=15, decided_by="code", known=False,
                         reasoning="Hosting authorization not stated in the documents; unknown.")
    if need == "none":
        score, why = 15, "Documents say no hosting authorization is required."
    else:
        gap = _rank(HOSTING_ORDER, need) - _rank(HOSTING_ORDER, have)
        score = 15 if gap <= 0 else 6 if gap <= 2 else 2
        why = f"Requires {need}; company has delivered at {have}."
    return ScoreLine(dimension="compliance_readiness", score=score, max_score=15, decided_by="code", reasoning=why,
                     citations=cites)


def not_scored(dimension: str, why: str) -> ScoreLine:
    return ScoreLine(dimension=dimension, score=0, max_score=MAX[dimension], decided_by="code", reasoning=why,
                     known=False)


def scale_score(intel: VerifiedIntel, profile: dict[str, Any]) -> ScoreLine:
    cap = float(profile.get("max_comfortable_contract_value_usd", 0))
    est = intel.comparable_median_usd
    if est is None:
        return ScoreLine(dimension="scale_and_value", score=0, max_score=10, decided_by="code", known=False,
                         reasoning="Value unknown: no same-work award with a usable amount was found.")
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


MODEL_DIMS = ("technical_match", "past_performance", "competitive_position")
ORDER = ["technical_match", "past_performance", "compliance_readiness", "scale_and_value", "competitive_position"]


def band(total: int) -> str:
    return "bid" if total >= THRESHOLDS[1] else "bid_with_teaming" if total >= THRESHOLDS[0] else "no_bid"


def decide(gate_results: list[GateResult], lines: list[ScoreLine], gaps: list[str] | None = None,
           teaming: list[str] | None = None) -> Decision:
    """Total and recommendation, in code. Missing-data policy (bounds):

    - total     = known points, unknown inputs counted as 0
    - total_max = known points, unknown inputs at full marks
    - a failed mandatory gate always means no_bid (total capped at 20)
    - otherwise, if both bounds land in the same band, that band is the outcome
    - if the bounds straddle a threshold, or a mandatory gate is unresolved while a bid is still
      possible, the outcome is needs_review: the system won't guess
    """
    present = {l.dimension for l in lines}
    missing = [d for d in MODEL_DIMS if d not in present]
    lo = sum(l.score for l in lines if l.known)
    hi = lo + sum(l.max_score for l in lines if not l.known) + sum(MAX[d] for d in missing)
    failed = [g for g in gate_results if g.status == "fail"]
    unresolved = [g for g in gate_results if g.status == "unknown"]
    open_items: list[str] = []
    capped = bool(failed) and lo > GATE_FAIL_CAP
    if failed:
        lo = hi = min(lo, GATE_FAIL_CAP)
        rec = "no_bid"
    else:
        r_lo, r_hi = band(lo), band(hi)
        open_items += [f"{g.gate} gate unresolved: {g.reasoning}" for g in unresolved if r_hi != "no_bid"]
        if r_lo != r_hi:
            unknown = [l.dimension for l in lines if not l.known] + missing
            open_items.append(f"score could be {lo} to {hi} depending on unknown inputs ({', '.join(unknown)})")
        rec = "needs_review" if open_items else r_lo
    borderline = rec != "needs_review" and not failed and lo == hi and any(abs(lo - t) <= BORDERLINE for t in THRESHOLDS)
    lines = sorted(lines, key=lambda l: ORDER.index(l.dimension))
    return Decision(gates=gate_results, lines=lines, total=lo, total_max=hi, capped=capped, recommendation=rec,
                    borderline=borderline, missing=missing, open_items=open_items,
                    gaps=gaps or [], teaming_suggestions=teaming or [])


# ---------------------------------------------------------------- fallbacks (used when a model step fails)


def empty_extraction() -> RequirementsExtraction:
    """Nothing read from the documents. Clearance and hosting become unknown, so gates go to 'unknown'."""
    return RequirementsExtraction(
        scope_summary="", set_aside_text=None, naics=None, response_deadline=None,
        facility_clearance_level="not_stated", personnel_clearance_level="not_stated", hosting_level="not_stated",
        evaluation_basis=None, requirements=[], ambiguities=[],
    )


def fallback_intel(rows: dict[str, dict[str, Any]]) -> CompetitiveIntel:
    """Intel agent failed: show the largest baseline awards as unreviewed leads. Every label is
    'unknown', so none of them can become an incumbent or enter the price sample."""
    top = sorted(rows, key=lambda aid: _amount(rows[aid]) or 0, reverse=True)[:5]
    return CompetitiveIntel(
        candidates=[{"award_id": aid, "label": "unknown",
                     "reason": "Largest award in the baseline search; not reviewed (intel step unavailable)."}
                    for aid in top],
        searches_run=["baseline: agency + NAICS"], confidence="low",
        notes="Intel agent unavailable; showing unreviewed leads only. Contract value unknown.",
    )


def build_narrative(
    facts: Facts, req: RequirementsExtraction, intel: VerifiedIntel, d: Decision, ms: ModelScores | None
) -> Narrative:
    """The brief's text, written by code from verified data. Same inputs, same words, every time.

    Facts carry the citations or award ids they came from. Model-written phrases (requirement
    text, score reasoning, gaps) appear only after they passed validation, and are labeled.
    """
    label = {"bid": "Bid", "bid_with_teaming": "Bid with a teaming partner", "no_bid": "No bid",
             "needs_review": "Needs review"}[d.recommendation]
    failed = [g for g in d.gates if g.status == "fail"]
    unknown = [g for g in d.gates if g.status == "unknown"]
    if d.recommendation == "needs_review":
        span = f"{d.total} to {d.total_max}" if d.total_max not in (None, d.total) else f"{d.total}"
        return_headline = f"Needs review ({span}/100): " + "; ".join(d.open_items) + "."
    else:
        return_headline = None
    if failed:
        reason = "fails " + ", ".join(g.gate for g in failed)
    elif d.recommendation == "needs_review":
        reason = ""
    else:
        low = sorted(d.lines, key=lambda l: l.score / l.max_score)[:2]
        band = ("clears the 70-point bid line" if d.total >= 70 else "between 50 and 70" if d.total >= 50
                else "below the 50-point line")
        reason = f"{band}; lowest: " + ", ".join(
            f"{l.dimension.replace('_', ' ')} {l.score}/{l.max_score}" for l in low)
    headline = return_headline or (f"{label} ({d.total}/100): {reason}." + (" Borderline score." if d.borderline else ""))

    order = {"eligibility": 0, "security": 1, "technical": 2, "personnel": 3, "schedule": 4, "evaluation": 5}
    reqs = sorted(req.requirements, key=lambda r: order.get(r.category, 9))
    scope = []
    if req.scope_summary:
        scope.append(Claim(text=req.scope_summary, kind="judgment"))
    scope += [Claim(text=r.text, kind="fact", citations=r.citations[:1]) for r in reqs[:6]]

    # scores and their reasons are already in the decision table; this section is just the gaps
    fit = [Claim(text=g, kind="judgment") for g in d.gaps]

    competition = [Claim(text=f"{i.name}: {len(i.awards)} same-work award(s), ${i.total_usd:,.0f} total.",
                         kind="fact", award_ids=[a.award_id for a in i.awards]) for i in intel.incumbents[:3]]
    if intel.price_sample:
        ids = [p.award_id for p in intel.price_sample]
        competition.append(Claim(
            text=f"Value estimate: median ${intel.comparable_median_usd:,.0f} from {len(ids)} same-work award(s).",
            kind="fact", award_ids=ids))
    else:
        competition.append(Claim(text="Contract value unknown: no same-work award with a usable amount.", kind="judgment"))
    if intel.adjacent:
        competition.append(Claim(
            text="Adjacent work (not priced): " + ", ".join(i.name for i in intel.adjacent[:3]) + ".",
            kind="fact", award_ids=[a.award_id for i in intel.adjacent[:3] for a in i.awards]))
    if intel.leads:
        competition.append(Claim(
            text="Unreviewed leads from the baseline search: " + ", ".join(i.name for i in intel.leads[:3]) + ".",
            kind="fact", award_ids=[a.award_id for i in intel.leads[:3] for a in i.awards]))

    steps = [f"Do not pursue: {g.gate} gate fails ({g.reasoning})" for g in failed]
    if not failed:
        steps += [f"Confirm with the contracting officer: {g.gate} ({g.reasoning})" for g in unknown]
        steps += [f"Teaming: {t}" for t in d.teaming_suggestions]
        if d.borderline or d.recommendation == "needs_review":
            steps.append("Have a capture lead review before deciding; the score is not conclusive.")
        if facts.response_deadline:
            steps.append(f"Response due {facts.response_deadline} ({facts.days_until_deadline} days).")
    return Narrative(headline=headline, scope=scope, fit=fit, competition=competition, next_steps=steps,
                     open_questions=list(req.ambiguities))


def screen(summaries: list[dict[str, Any]], profile: dict[str, Any], today: date | None = None) -> ScreenResult:
    """First-pass screen on SAM.gov metadata only: set-aside, NAICS, days left. No model."""
    certs = set(profile.get("certifications", []))
    registered = {str(n) for n in profile.get("naics_registered", [])}
    decisions = []
    for s in summaries:
        f = normalize(s, today)
        why = []
        if f.set_aside_category and f.set_aside_category not in certs:
            why.append(f"set-aside {f.set_aside_category} not held")
        if f.naics and f.naics not in registered:
            why.append(f"NAICS {f.naics} not registered")
        if f.days_until_deadline is not None and f.days_until_deadline < MIN_DAYS:
            why.append(f"only {f.days_until_deadline} days left")
        decisions.append(ScreenDecision(notice_id=f.notice_id, priority="skip" if why else "deep_triage",
                                        reason="; ".join(why) or "passes metadata gates"))
    # notices with attachments first (they have a PWS to read), then the most time left
    days = {s["noticeId"]: normalize(s, today).days_until_deadline or -1 for s in summaries}
    files = {s["noticeId"]: s.get("attachments") or 0 for s in summaries}
    for d in decisions:
        if d.priority == "deep_triage" and not files[d.notice_id]:
            d.reason += "; no attachments yet, so likely too thin to judge"
    decisions.sort(key=lambda x: (x.priority != "deep_triage", files[x.notice_id] == 0, -days[x.notice_id]))
    return ScreenResult(decisions=decisions)


def skill_text() -> str:
    folder: Path = settings.skills_dir / "capability-fit"
    parts = [(folder / "SKILL.md").read_text()]
    for f in sorted(folder.glob("*.yaml")):
        parts.append(f"\n## {f.name}\n```yaml\n{f.read_text()}\n```")
    return "\n".join(parts)
