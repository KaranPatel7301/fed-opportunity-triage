"""Grounding check: verifies citations in code, with no LLM in the loop.

A cited quote must actually appear in the paragraph it points to, and an award
id must be one the intel agent actually got back from USAspending. Fact claims
with no evidence fail. Judgment claims (the scorer's opinion) may stand alone.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from pydantic import BaseModel

from triage.schemas import Break, Citation, Narrative, RequirementsExtraction

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).strip().lower().rstrip(".")


def quote_found(quote: str, paragraph: str, threshold: float = 0.9) -> bool:
    q, p = normalize(quote), normalize(paragraph)
    if not q:
        return False
    if q in p:
        return True
    # tolerate tiny copy differences (dropped comma, ellipsis) but not paraphrase
    m = SequenceMatcher(None, p, q, autojunk=False).find_longest_match(0, len(p), 0, len(q))
    return m.size / len(q) >= threshold


class Issue(BaseModel):
    where: str
    claim: str
    problem: str


class GroundingReport(BaseModel):
    checked: int
    passed: int
    issues: list[Issue]
    removed_claims: list[str] = []

    @property
    def ok(self) -> bool:
        return not self.issues


def _check_citation(c: Citation, paragraphs: dict[str, str]) -> str | None:
    if c.paragraph_id not in paragraphs:
        return f"paragraph {c.paragraph_id} does not exist"
    if not quote_found(c.quote, paragraphs[c.paragraph_id]):
        return f'quote not found in {c.paragraph_id}: "{c.quote[:80]}"'
    return None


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
    report = GroundingReport(checked=checked, passed=checked - len(issues), issues=issues)
    return req.model_copy(update={"requirements": kept}), report, breaks


SECTIONS = ("scope", "fit", "competition")


def check_narrative(n: Narrative, paragraphs: dict[str, str], known_award_ids: set[str]) -> GroundingReport:
    issues, checked = [], 0
    for section in SECTIONS:
        for claim in getattr(n, section):
            checked += 1
            problems = [p for c in claim.citations if (p := _check_citation(c, paragraphs))]
            problems += [f"award id {a} was never returned by USAspending" for a in claim.award_ids if a not in known_award_ids]
            if claim.kind == "fact" and not claim.citations and not claim.award_ids:
                problems.append("fact claim has no citation or award id")
            issues += [Issue(where=section, claim=claim.text, problem=p) for p in problems]
    failed_claims = {i.claim for i in issues}
    return GroundingReport(checked=checked, passed=checked - len(failed_claims), issues=issues)


def strip_failed(n: Narrative, report: GroundingReport) -> tuple[Narrative, list[str]]:
    """Fail closed: anything still unverified after revision is removed and listed."""
    bad = {i.claim for i in report.issues}
    update = {sec: [c for c in getattr(n, sec) if c.text not in bad] for sec in SECTIONS}
    return n.model_copy(update=update), sorted(bad)
