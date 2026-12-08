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


# Clause boundaries in the source: sentence ends and semicolons (not decimal points like 3.5),
# and a comma before and/but/or/except/unless. Splitting never drops a word, so word positions
# line up with normalize(paragraph).
_SPLIT = re.compile(r"(?<!\d)\.(?!\d)|[;:!?]|,(?=\s*(?:and|but|or|except|unless)\b)")
_HEDGE = {"may", "might", "could", "should", "if", "unless", "except", "optional", "preferred", "desired",
          "possibly", "tbd"}
# Who or what the clause is about. A level only counts for a field when its clause names that subject.
SUBJECT = {
    "facility_clearance_level": r"\b(facility (security )?clearance|fcl|cleared facility|dd ?254)\b",
    "personnel_clearance_level": r"\b(personnel|employees?|staff|individuals?|positions?|team members?|workers?|"
                                 r"installers?|engineers?|analysts?|technicians?|(background )?investigations?|"
                                 r"adjudicat\w*)\b",
    "hosting_level": r"\b(fedramp|impact level|il ?[2-6]|hosting|hosted|cloud|csp|authorization|ato|systems?|"
                     r"environment|saas|paas|iaas|platform)\b",
}
_OTHER = {"facility_clearance_level": "personnel_clearance_level",
          "personnel_clearance_level": "facility_clearance_level"}


def _clauses(paragraph: str) -> tuple[list[str], list[int], list[str]]:
    """Normalized words of the paragraph, the clause each word belongs to, and each clause's text."""
    words: list[str] = []
    owner: list[int] = []
    texts: list[str] = []
    for i, raw in enumerate(_SPLIT.split(paragraph.translate(_TYPO))):
        ws = normalize(raw).split()
        texts.append(" ".join(ws))
        words += ws
        owner += [i] * len(ws)
    return words, owner, texts


def _occurrences(quote: str, words: list[str]) -> list[tuple[int, int]]:
    """Every place the quote occurs, as (first word, last word). Same matching rule as quote_found."""
    pieces = [p for p in (normalize(s).split() for s in _ELLIPSIS.split(quote)) if p]
    if not pieces:
        return []

    def find(piece: list[str], start: int) -> int | None:
        return next((j for j in range(start, len(words) - len(piece) + 1) if words[j:j + len(piece)] == piece), None)

    out = []
    for s in range(len(words) - len(pieces[0]) + 1):
        if words[s:s + len(pieces[0])] != pieces[0]:
            continue
        pos, end = s + len(pieces[0]), s + len(pieces[0]) - 1
        for piece in pieces[1:]:
            at = find(piece, pos)
            if at is None or _NEGATION & set(words[pos:at]):
                break
            pos, end = at + len(piece), at + len(piece) - 1
        else:
            out.append((s, end))
    return out


def _clause_verdict(field: str, level: str, clause: str) -> str:
    """supported | negated | hedged | wrong_subject | no_subject | absent, for one source clause."""
    words = set(clause.split())
    negated, hedged = bool(_NEGATION & words), bool(_HEDGE & words)
    if level == "none":
        if not (negated and re.search(NONE_TOPIC[field], clause)):
            return "absent"
        if any(re.search(p, clause) for p in LEVEL_TERMS[field].values()):
            return "hedged"  # "no Top Secret clearance is required" rules out one level, not all of them
        if field in _OTHER and re.search(SUBJECT[_OTHER[field]], clause) and not re.search(SUBJECT[field], clause):
            return "wrong_subject"
        return "hedged" if hedged else "supported"
    if not re.search(LEVEL_TERMS[field][level], clause):
        return "absent"
    if negated:
        return "negated"
    if hedged:
        return "hedged"
    if re.search(SUBJECT[field], clause):
        return "supported"
    if field in _OTHER and re.search(SUBJECT[_OTHER[field]], clause):
        return "wrong_subject"
    return "no_subject"


def clause_support(field: str, level: str, quote: str, paragraph: str) -> str:
    """Does the source support this level, judged on the complete clause(s) around every place
    the quote occurs (not on the excerpt alone)? Returns supported, negated, wrong_subject,
    ambiguous or absent. Conflicting occurrences, hedges and clauses with no clear subject are
    ambiguous: the field becomes unknown and the decision goes to review."""
    words, owner, texts = _clauses(paragraph)
    results = []
    for s, e in _occurrences(quote, words):
        v = {_clause_verdict(field, level, texts[i]) for i in range(owner[s], owner[e] + 1)} - {"absent"}
        if "supported" in v and v & {"negated", "hedged"}:
            results.append("ambiguous")
        elif "negated" in v:
            results.append("negated")
        elif v & {"hedged", "no_subject"}:
            results.append("ambiguous")
        elif "supported" in v:
            results.append("supported")
        elif "wrong_subject" in v:
            results.append("wrong_subject")
    if not results:
        return "absent"
    if all(r == "supported" for r in results):
        return "supported"
    if "supported" in results:
        return "ambiguous"  # the same words support the level in one clause and not in another
    return next(r for r in ("negated", "wrong_subject", "ambiguous") if r in results)


_VERDICT_NOTE = {
    "negated": ("removed", "the source clause negates it"),
    "wrong_subject": ("removed", "the source clause is about a different subject"),
    "absent": ("removed", "the source clause does not state this level"),
    "ambiguous": ("needs_review", "the source clause is hedged, conflicting or has no clear subject"),
}


def check_constraints(
    req: RequirementsExtraction, paragraphs: dict[str, str]
) -> tuple[RequirementsExtraction, list[Issue], list[Break]]:
    """Bind each clearance and hosting value to its source clause. A value whose clause is missing,
    misquoted, too long, negated, about another subject, hedged or conflicting is downgraded to
    not_stated (unknown); hedged or conflicting ones are logged as needs_review."""
    update: dict[str, object] = {}
    issues: list[Issue] = []
    breaks: list[Break] = []
    for field, ev_field in EVIDENCE.items():
        level, ev = getattr(req, field), getattr(req, ev_field)
        if level == "not_stated":
            update[ev_field] = None
            continue
        resolution = "removed"
        if ev is None:
            problem = "no supporting clause given"
        else:
            problem = _check_citation(ev, paragraphs)
            if not problem:
                verdict = clause_support(field, level, ev.quote, paragraphs[ev.paragraph_id])
                if verdict != "supported":
                    resolution, why = _VERDICT_NOTE[verdict]
                    what = f'{field.replace("_level", "").replace("_", " ")} {level.replace("_", " ")}'
                    problem = f'{why}, so it does not support {what}: "{ev.quote[:80]}"'
        if problem:
            issues.append(Issue(where=field, claim=level, problem=problem))
            breaks.append(Break(stage="reconcile", field=field, system_of_record=None,
                                found=f"{level}" + (f' ("{ev.quote[:60]}")' if ev else ""),
                                resolution=resolution, note=f"{problem[0].upper()}{problem[1:]}; treated as not stated."))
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
