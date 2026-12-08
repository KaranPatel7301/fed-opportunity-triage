"""Grounding check: verifies citations in code, with no LLM in the loop.

A cited quote must actually appear in the paragraph it points to, and an award
id must be one the intel agent actually got back from USAspending. Fact claims
with no evidence fail. Judgment claims (the scorer's opinion) may stand alone.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from triage.schemas import Break, Citation, Narrative, RequirementsExtraction

MAX_QUOTE_WORDS = 40
_TYPO = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "\u00a0": " "})
_ELLIPSIS = re.compile(r"\[\.\.\.\]|\.\.\.|…")
_NEGATION = {"no", "not", "none", "without", "never", "nor", "non"}


def normalize(text: str) -> str:
    """Case, whitespace, typography and punctuation only. Every word and digit survives, so
    numbers, units and negations still have to match exactly ("30 days" never matches "90 days")."""
    text = re.sub(r"[^\w\s]", " ", text.translate(_TYPO))
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_found(quote: str, paragraph: str) -> bool:
    """Exact match after normalize(), on whole words. An ellipsis splits the quote into pieces
    that must appear in order; the skipped text may not contain a negation."""
    pieces = [normalize(s) for s in _ELLIPSIS.split(quote)]
    pieces = [s for s in pieces if s]
    if not pieces:
        return False
    p, pos = f" {normalize(paragraph)} ", 0
    for i, piece in enumerate(pieces):
        at = p.find(f" {piece} ", pos)
        if at < 0:
            return False
        if i and _NEGATION & set(p[pos:at].split()):
            return False  # "is ... required" must not hide "is not required"
        pos = at + len(piece) + 1
    return True


class Issue(BaseModel):
    where: str
    claim: str
    problem: str


class GroundingReport(BaseModel):
    checked: int
    passed: int
    issues: list[Issue]
    removed_claims: list[str] = []
    facts: int = 0  # fact claims in the brief (each must carry a citation or award id)
    facts_supported: int = 0  # fact claims whose every citation and award id checked out
    judgments: int = 0  # model or rule judgments, shown labeled as judgments, not counted as facts

    @property
    def ok(self) -> bool:
        return not self.issues


def _check_citation(c: Citation, paragraphs: dict[str, str]) -> str | None:
    if c.paragraph_id not in paragraphs:
        return f"paragraph {c.paragraph_id} does not exist"
    if len(c.quote.split()) > MAX_QUOTE_WORDS:
        return f"quote longer than {MAX_QUOTE_WORDS} words; cite the clause, not the paragraph"
    if not quote_found(c.quote, paragraphs[c.paragraph_id]):
        return f'quote not found in {c.paragraph_id}: "{c.quote[:80]}"'
    return None


# What a quote must say for each level. Matched against normalize()d text.
LEVEL_TERMS: dict[str, dict[str, str]] = {
    "facility_clearance_level": {
        "confidential": r"\bconfidential\b",
        "secret": r"(?<!top )\bsecret\b",
        "top_secret": r"\btop secret\b",
    },
    "personnel_clearance_level": {
        "public_trust": r"\bpublic trust\b|\btier ?(1|2|2s)\b|\bt ?[12]s?\b|\b(low|moderate) risk\b",
        "secret": r"(?<!top )\bsecret\b",
        "top_secret": r"\btop secret\b|\bts\b",
        "ts_sci": r"\bsci\b",
    },
    "hosting_level": {
        "fedramp_low": r"\bfedramp (low|li saas|tailored)\b",
        "fedramp_moderate": r"\bfedramp moderate\b",
        "fedramp_high": r"\bfedramp high\b",
        "il2": r"\b(il ?2|impact level 2)\b",
        "il4": r"\b(il ?4|impact level 4)\b",
        "il5": r"\b(il ?5|impact level 5)\b",
        "il6": r"\b(il ?6|impact level 6)\b",
    },
}
# A "none" level needs the topic plus a negation in the same clause.
NONE_TOPIC = {
    "facility_clearance_level": r"\b(facility (security )?clearance|fcl)\b",
    "personnel_clearance_level": r"\b(clearance|background investigation|investigation)\b",
    "hosting_level": r"\b(fedramp|impact level|authorization|ato|cloud|hosting)\b",
}
EVIDENCE = {"facility_clearance_level": "facility_clearance_evidence",
            "personnel_clearance_level": "personnel_clearance_evidence",
            "hosting_level": "hosting_evidence"}


_CLAUSE = re.compile(r"[.;:!?]|,\s*(?:and|but|or)\b")


def states_level(field: str, level: str, quote: str) -> bool:
    """Does the (already verified) quote actually state this level? Checked clause by clause:
    "none" needs the topic and a negation in one clause; any other level needs its term in a
    clause with no negation ("FedRAMP High is not required" does not state fedramp_high).
    When unsure this returns False, which makes the field unknown rather than wrong."""
    clauses = [normalize(c) for c in _CLAUSE.split(quote.translate(_TYPO))]
    for q in filter(None, clauses):
        negated = bool(_NEGATION & set(q.split()))
        if level == "none":
            if negated and re.search(NONE_TOPIC[field], q):
                return True
        elif (pattern := LEVEL_TERMS[field].get(level)) and re.search(pattern, q) and not negated:
            return True
    return False


def check_constraints(
    req: RequirementsExtraction, paragraphs: dict[str, str]
) -> tuple[RequirementsExtraction, list[Issue], list[Break]]:
    """Bind each clearance and hosting value to its clause. A value whose clause is missing,
    misquoted, too long, or doesn't state that level is downgraded to not_stated (unknown)."""
    update: dict[str, object] = {}
    issues: list[Issue] = []
    breaks: list[Break] = []
    for field, ev_field in EVIDENCE.items():
        level, ev = getattr(req, field), getattr(req, ev_field)
        if level == "not_stated":
            update[ev_field] = None
            continue
        if ev is None:
            problem = "no supporting clause given"
        else:
            problem = _check_citation(ev, paragraphs)
            if not problem and not states_level(field, level, ev.quote):
                problem = f'clause does not state {level.replace("_", " ")}: "{ev.quote[:80]}"'
        if problem:
            issues.append(Issue(where=field, claim=level, problem=problem))
            breaks.append(Break(stage="reconcile", field=field, system_of_record=None,
                                found=f"{level}" + (f' ("{ev.quote[:60]}")' if ev else ""),
                                resolution="removed", note=f"{problem.capitalize()}; treated as not stated."))
            update[field], update[ev_field] = "not_stated", None
    return req.model_copy(update=update), issues, breaks


def check_extraction(
    req: RequirementsExtraction, paragraphs: dict[str, str]
) -> tuple[RequirementsExtraction, GroundingReport, list[Break]]:
    """Drop citations that don't verify; drop requirements left with none. Each drop is a break."""
    issues, breaks, kept, checked = [], [], [], 0
    for r in req.requirements:
        good = []
        for c in r.citations:
            checked += 1
            if problem := _check_citation(c, paragraphs):
                issues.append(Issue(where=r.id, claim=r.text, problem=problem))
            else:
                good.append(c)
        if good:
            kept.append(r.model_copy(update={"citations": good}))
        else:
            breaks.append(Break(stage="reconcile", field=f"requirement {r.id}", system_of_record=None, found=r.text,
                                resolution="removed", note="No citation matched the source text."))
    req = req.model_copy(update={"requirements": kept})
    req, field_issues, field_breaks = check_constraints(req, paragraphs)
    checked += sum(1 for f in EVIDENCE if getattr(req, f) != "not_stated") + len(field_issues)
    issues += field_issues
    report = GroundingReport(checked=checked, passed=checked - len(issues), issues=issues)
    return req, report, breaks + field_breaks


SECTIONS = ("scope", "fit", "competition")


def check_narrative(n: Narrative, paragraphs: dict[str, str], known_award_ids: set[str]) -> GroundingReport:
    issues, checked, facts, supported, judgments = [], 0, 0, 0, 0
    for section in SECTIONS:
        for claim in getattr(n, section):
            checked += 1
            problems = [p for c in claim.citations if (p := _check_citation(c, paragraphs))]
            problems += [f"award id {a} was never returned by USAspending" for a in claim.award_ids if a not in known_award_ids]
            if claim.kind == "fact" and not claim.citations and not claim.award_ids:
                problems.append("fact claim has no citation or award id")
            issues += [Issue(where=section, claim=claim.text, problem=p) for p in problems]
            if claim.kind == "fact":
                facts += 1
                supported += not problems
            else:
                judgments += 1
    failed_claims = {i.claim for i in issues}
    return GroundingReport(checked=checked, passed=checked - len(failed_claims), issues=issues,
                           facts=facts, facts_supported=supported, judgments=judgments)


def strip_failed(n: Narrative, report: GroundingReport) -> tuple[Narrative, list[str]]:
    """Fail closed: anything still unverified after revision is removed and listed."""
    bad = {i.claim for i in report.issues}
    update = {sec: [c for c in getattr(n, sec) if c.text not in bad] for sec in SECTIONS}
    return n.model_copy(update=update), sorted(bad)
