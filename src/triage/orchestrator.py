"""Orchestrator: the MCP client that runs one opportunity through eight stages.

Built like a reconciliation pipeline. Code owns every step that structured data can
answer; the model is used only where the input is free text or the output is a
judgment, and everything it returns is checked before the next stage sees it.

    1 ingest     code    MCP get_opportunity + read_document
    2 normalize  code    SAM.gov metadata -> typed Facts (system of record)
    3 extract    model   PWS text -> typed requirements with cited quotes
    4 reconcile  code    verify every citation; compare extracted fields to Facts; log breaks
    5 enrich     both    baseline award search (code) + intel agent (model) -> verify ids, recompute $ (code)
    6 score      both    gates, compliance, scale (code) + fit labels (model) -> points, total, rec (code)
    7 write      code    the brief is assembled from verified data by templates
    8 verify     code    final citation check; anything unverified is removed
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sys
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, AsyncIterator

from mcp import Client
from mcp.client.stdio import StdioServerParameters
from pydantic import BaseModel

from triage import rules
from triage.agents import extractor, grounding, intel, judge
from triage.config import REPO_ROOT, settings
from triage.data.cache import SourceError, redact
from triage.data.documents import PARSER_VERSION
from triage.llm import LLM, PROMPT_VERSION, McpTools
from triage.schemas import (
    Audit,
    Break,
    Decision,
    Facts,
    FitAssessment,
    ModelScores,
    Narrative,
    RequirementsExtraction,
    ScreenResult,
    VerifiedIntel,
)
from triage.trace import Trace

PARA_LINE = re.compile(r"^\[([^\]]+#p\d+)\] (.*)$", re.M)
PAGE_HEAD = re.compile(r"^### .* paragraphs (\d+)-(\d+) of (\d+)$", re.M)
NEXT_PAGE = re.compile(r"^\[[^\]]+#more\] next start=(\d+)$", re.M)
MAX_DOC_CHARS = 160_000  # document text sent to the extractor, across all documents (~40k tokens)


class RunFailed(RuntimeError):
    """A run that cannot go on. The message is short, says what to do, and is safe to show."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind

    _CAUSE = {
        "offline_miss": "it is not saved locally and offline mode is on",
        "missing_key": "live mode is on but SAM_API_KEY is not set",
        "quota": "the SAM.gov daily request limit for this API key is used up",
        "not_found": "SAM.gov has no notice with this ID posted in the last year",
    }
    _ACTION = {
        "offline_miss": "Pick a saved notice, or set TRIAGE_MODE=live with a SAM_API_KEY to fetch it.",
        "missing_key": "Add SAM_API_KEY to .env, or pick a saved notice.",
        "quota": "The limit resets tomorrow; saved notices still work.",
        "not_found": "Check the notice ID.",
        "unavailable": "Try again later; saved notices still work.",
    }

    @classmethod
    def fetch(cls, notice_id: str, kind: str | None, detail: str) -> RunFailed:
        """The notice itself could not be loaded, from a get_opportunity error object."""
        kind = kind or "error"
        cause = cls._CAUSE.get(kind) or redact(detail) or "unknown error"
        action = cls._ACTION.get(kind, "")
        return cls(kind, f"Could not fetch {notice_id}: {cause}. {action}".strip())


def failure_message(exc: BaseException) -> str:
    """One line for the CLI and the UI. The MCP client runs inside a task group, so a failure
    arrives wrapped in (possibly nested) exception groups: unwrap to the first real cause."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = next((e for e in exc.exceptions if not isinstance(e, asyncio.CancelledError)), exc.exceptions[0])
    if isinstance(exc, RunFailed):
        return str(exc)
    if isinstance(exc, SourceError):  # raised directly, e.g. with an in-process server
        return f"{redact(str(exc))}. {RunFailed._ACTION.get(exc.kind, '')}".strip()
    return f"Run failed: {type(exc).__name__}: {redact(str(exc))}"


async def read_documents(
    tools: McpTools, notice_id: str, docs: list[dict[str, Any]], budget: int = MAX_DOC_CHARS
) -> tuple[list[str], list[Break]]:
    """Page through every document until the budget runs out. Whatever isn't read is named in a
    break and in the text the extractor sees, so a clause on page 9 is either read or reported."""
    pages: list[str] = []
    breaks: list[Break] = []
    used = 0
    for d in docs:
        start, total = 1, d.get("paragraphs")
        while True:
            if used >= budget:
                gap = f"{d['doc_id']} paragraphs {start}-{total or '?'} of {total or '?'}"
                pages.append(f"[NOTE: {gap} were not read (input limit). Treat anything there as unknown.]")
                breaks.append(Break(stage="ingest", field="document coverage", system_of_record=None, found=gap,
                                    resolution="needs_review", note="Not read within the input limit; "
                                    "requirements stated only there are unknown."))
                break
            page = await tools.call("orchestrator", "read_document",
                                    {"notice_id": notice_id, "doc_id": d["doc_id"], "start": start})
            pages.append(page)
            used += len(page)
            if head := PAGE_HEAD.search(page):
                total = int(head.group(3))
            nxt = NEXT_PAGE.search(page)
            if not nxt:
                break
            start = int(nxt.group(1))
    return pages, breaks

STAGES = [
    ("ingest", "code"), ("normalize", "code"), ("extract", "model"), ("reconcile", "code"),
    ("enrich", "code + model"), ("score", "code + model"), ("write", "code"), ("verify", "code"),
]  # fmt: skip


@asynccontextmanager
async def connect(in_process: bool = False) -> AsyncIterator[Client]:
    """Stdio subprocess by default (same as Claude Desktop would launch it); in-process for tests."""
    if in_process:
        from triage.mcp_server import server

        target: Any = server
    else:
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
        target = StdioServerParameters(command=sys.executable, args=["-m", "triage.mcp_server"], env=env)
    async with Client(target) as client:
        yield client


SCHEMA_VERSION = 3
# 1: model picked scores, no clause or price evidence stored
# 2: labels -> code points, evidence bound, but awards Claude didn't classify were dropped from scoring
# 3: every retrieved award is classified or kept as unclassified, and carried into the score range
LEGACY_NOTE = {
    1: "saved before evidence binding. Judgment scores were picked by the model, incumbents were "
       "model-reported, and clearance, hosting and price evidence was not stored.",
    2: "saved before award reconciliation. Retrieved awards that Claude left unclassified were not "
       "carried into the competition and value scores, which can overstate both.",
}


class RunResult(BaseModel):
    schema_version: int = 1  # absent in files saved before versioning, so they load as legacy
    run_id: str
    facts: Facts
    opportunity: dict[str, Any]
    requirements: RequirementsExtraction
    requirements_grounding: grounding.GroundingReport
    intel: VerifiedIntel
    fit: FitAssessment | None = None  # model labels behind technical and past performance points
    model_scores: ModelScores | None = None  # legacy (schema 1) only
    decision: Decision
    narrative: Narrative
    narrative_grounding: grounding.GroundingReport
    breaks: list[Break]
    award_ids_seen: list[str] = []  # every award row USAspending returned during this run
    sources: dict[str, str]  # full text of every cited paragraph, so the UI can show the evidence
    profile_refs: dict[str, str] = {}  # capability and past performance ids -> names, for the evidence
    degraded: list[str]  # model stages that failed and used a deterministic fallback
    audit: Audit
    elapsed_s: float
    cost: dict[str, Any]
    events: list[dict[str, Any]]

    @property
    def notice_id(self) -> str:
        return self.facts.notice_id

    @property
    def legacy(self) -> bool:
        return self.schema_version < SCHEMA_VERSION


def _hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _profile_refs(profile: dict[str, Any]) -> dict[str, str]:
    caps = {c["id"]: c["name"] for c in profile.get("core_capabilities", []) if "id" in c}
    refs = {p["id"]: f"{p['client']} ({p.get('role', '?').replace('_', ' ')}, {p.get('years', '?')})"
            for p in profile.get("past_performance", []) if "id" in p}
    return caps | refs


def load_run(path: str | Path) -> RunResult:
    """Read a saved result, including ones saved by older versions. Legacy results load with their
    original scores; fields they never had (field evidence, price sample, labels) stay empty, and
    render_markdown and the UI mark them as legacy rather than pretending the evidence exists."""
    return RunResult.model_validate_json(Path(path).read_text())


# Cap each model stage so a hung upstream can't leave the UI spinning for ~15–45 minutes
# (SDK timeout × retries × three stages). The deterministic fallback still runs.
STAGE_DEADLINE_S = 120


def _fallback_note(exc: BaseException) -> str:
    """Short, user-facing reason for a model-stage fallback. Never dump raw schema error text."""
    from pydantic import ValidationError

    if isinstance(exc, TimeoutError):  # asyncio.TimeoutError is an alias of TimeoutError on 3.11+
        return f"Model step timed out after {STAGE_DEADLINE_S}s; used the deterministic fallback."
    if isinstance(exc, ValidationError):
        n = exc.error_count()
        return (f"Claude's output didn't match the schema ({n} error{'s' if n != 1 else ''}); "
                "used the deterministic fallback.")
    return f"Model step failed; used the deterministic fallback. {redact(str(exc))[:160]}"


async def _guarded(trace: Trace, stage: str, coro: Any, fallback: Any, breaks: list[Break], degraded: list[str]):
    """Run a model step. If it still fails after the SDK's retries (or the stage deadline), use the
    deterministic fallback, log a break, and keep going. The run never dies because one model call did."""
    try:
        return await asyncio.wait_for(coro, timeout=STAGE_DEADLINE_S)
    except Exception as exc:  # noqa: BLE001 - any model failure takes the same safe path
        note = _fallback_note(exc)
        trace.emit(stage, "fallback", summary=note[:160])
        breaks.append(Break(stage=stage, field="model_step", system_of_record=None, found=type(exc).__name__,
                            resolution="needs_review", note=note))
        degraded.append(stage)
        return fallback()


async def triage_one(
    notice_id: str, client: Client, trace: Trace, llm: LLM | None = None, as_of: date | None = None
) -> RunResult:
    """Run one notice through the eight stages. as_of pins "today" so day counts (and therefore
    the timeline gate and the model inputs) are reproducible; default is the real date."""
    llm = llm or LLM(trace)
    # a pinned date also pins the award search window, for the baseline and the agent alike
    tools = McpTools(client, trace, {"search_awards": {"as_of": as_of.isoformat()}} if as_of else None)
    await tools.load()
    profile = rules.load_profile()
    breaks: list[Break] = []
    degraded: list[str] = []

    # 1 ingest ------------------------------------------------------------
    trace.stage("ingest", "start")
    opp = await tools.call_json("orchestrator", "get_opportunity", {"notice_id": notice_id})
    if "error" in opp:
        raise RunFailed.fetch(notice_id, opp.get("kind"), opp.get("detail", ""))
    doc_texts, coverage_breaks = await read_documents(tools, notice_id, opp["documents"])
    breaks += coverage_breaks
    documents = "\n\n".join(doc_texts)
    paragraphs = {pid: text for t in doc_texts for pid, text in PARA_LINE.findall(t)}
    meta = {k: v for k, v in opp.items() if k not in ("documents", "documentProblems")}
    for problem in opp.get("documentProblems", []):
        breaks.append(Break(stage="ingest", field="document", system_of_record=None, found=problem,
                            resolution="needs_review", note="Skipped; the run continued with the other documents."))
    if not paragraphs:
        breaks.append(Break(stage="ingest", field="documents", system_of_record=None, found="no readable text",
                            resolution="needs_review", note="Only SAM.gov metadata is available; requirements "
                            "and clearance levels will be unknown."))
    input_hash = hashlib.sha256(json.dumps([meta, documents], sort_keys=True).encode()).hexdigest()[:16]
    trace.stage("ingest", "done", f"{len(opp['documents'])} documents, {len(paragraphs)} paragraphs",
                documents=len(opp["documents"]), paragraphs=len(paragraphs))

    # 2 normalize ---------------------------------------------------------
    facts = rules.normalize(meta, as_of)
    meta["daysUntilDeadline"] = facts.days_until_deadline  # model inputs follow the pinned date
    trace.stage("normalize", "done", f"set-aside {facts.set_aside_category or 'none'}, NAICS {facts.naics}, "
                                     f"{facts.days_until_deadline} days left")

    # 3 extract (model), with the code half of enrich running alongside ----
    trace.stage("extract", "start")
    baseline_args = {k: v for k, v in {"agency": facts.agency_toptier, "subagency": facts.agency_subtier,
                                       "naics": facts.naics}.items() if v}

    async def baseline() -> str:
        text = await tools.call("orchestrator", "search_awards", baseline_args | {"limit": 15})
        if "subagency" in baseline_args and not rules.parse_award_rows([("search_awards", {}, text)]):
            # buying office name didn't match USAspending's; fall back to the department
            broad = {k: v for k, v in baseline_args.items() if k != "subagency"}
            text = await tools.call("orchestrator", "search_awards", broad | {"limit": 15})
        return text

    req, baseline_text = await asyncio.gather(
        _guarded(trace, "extract", extractor.extract(llm, meta, documents), rules.empty_extraction, breaks, degraded),
        baseline(),
    )
    trace.stage("extract", "done", f"{len(req.requirements)} requirements")
    if '"error"' in baseline_text[:200]:
        breaks.append(Break(stage="enrich", field="baseline_search", system_of_record=None, found=baseline_text[:160],
                            resolution="needs_review", note="USAspending unavailable; scale scored as unknown."))

    # 4 reconcile ---------------------------------------------------------
    req, req_report, cite_breaks = grounding.check_extraction(req, paragraphs)
    field_breaks = rules.reconcile(facts, req)
    breaks += cite_breaks + field_breaks
    trace.stage("reconcile", "done", f"{req_report.passed}/{req_report.checked} citations verified, "
                                     f"{len(cite_breaks) + len(field_breaks)} "
                                     f"break{'' if len(cite_breaks) + len(field_breaks) == 1 else 's'}")

    # 5 enrich ------------------------------------------------------------
    trace.stage("enrich", "start")
    scope_lines = [req.scope_summary] if req.scope_summary else [facts.title]
    scope_lines += [f"{r.id} ({r.category}): {r.text}" for r in req.requirements
                    if r.category in ("technical", "other", "personnel")][:15]
    raw_intel = await _guarded(
        trace, "enrich", intel.investigate(llm, tools, meta, "\n".join(scope_lines), baseline_text),
        lambda: rules.fallback_intel(rules.parse_award_rows(tools.history)), breaks, degraded,
    )
    verified, intel_breaks = rules.verify_intel(raw_intel, rules.parse_award_rows(tools.history))
    ok, failed = rules.award_search_status(tools.history)
    verified = verified.model_copy(update={"searches_ok": ok, "searches_failed": failed})
    breaks += intel_breaks
    n_inc = len(verified.incumbents)
    n_removed = sum(b.resolution == "removed" for b in intel_breaks)
    n_unclassified = sum(len(i.awards) for i in verified.unclassified)
    trace.stage("enrich", "done", f"{verified.awards_seen} awards seen, {n_inc} same-work incumbent"
                                  f"{'' if n_inc == 1 else 's'}, {len(verified.price_sample)} priced, "
                                  f"{n_removed} removed"
                                  + (f", {n_unclassified} unclassified" if n_unclassified else ""))

    # 6 score -------------------------------------------------------------
    trace.stage("score", "start")
    gate_results = rules.gates(facts, req, profile)
    if "extract" in degraded:  # levels are unknown because the reading step failed, not because the text is silent
        gate_results = [g.model_copy(update={"reasoning": "Unknown: requirement extraction failed, so clearance "
                                             "levels were not read."}) if g.gate == "clearance" else g
                        for g in gate_results]
    compliance = (rules.not_scored("compliance_readiness", "Not scored: requirement extraction failed.")
                  if "extract" in degraded else rules.compliance_score(req, profile))
    code_lines = [compliance, rules.scale_score(verified, profile)]
    fit = None
    if "extract" not in degraded and not rules.scored_requirements(req):
        breaks.append(Break(stage="score", field="requirements", system_of_record=None, found="0 requirements",
                            resolution="needs_review", note="No verified technical requirements to measure fit "
                            "against (often no attachments posted yet); fit left unknown instead of guessed."))
    elif "extract" not in degraded:
        fit = await _guarded(trace, "score", judge.judge(llm, req, verified, gate_results),
                             lambda: None, breaks, degraded)
    if fit is not None:
        fit, fit_breaks = rules.check_fit(fit, req, profile)
        breaks += fit_breaks
    fit_lines = rules.fit_lines(fit, req, profile, verified, paragraphs, as_of or date.today())
    decision = rules.decide(gate_results, code_lines + fit_lines,
                            fit.gaps if fit else [], fit.teaming_suggestions if fit else [])
    span = (f"{decision.total}" if decision.total_max == decision.total
            else f"{decision.total} to {decision.total_max}")
    trace.stage("score", "done", f"{decision.recommendation} ({span}/100)"
                                 + (", borderline" if decision.borderline else ""))

    # 7 write (code) ------------------------------------------------------
    narrative = rules.build_narrative(facts, req, verified, decision, fit)
    trace.stage("write", "done", f"{sum(len(getattr(narrative, s)) for s in grounding.SECTIONS)} claims, "
                                 "written by code")

    # 8 verify ------------------------------------------------------------
    # The brief is built from verified data, so this should always pass. It runs anyway as a
    # last guard (defense in depth): anything that fails is removed and logged, never shown.
    known_awards = set(rules.parse_award_rows(tools.history))
    report = grounding.check_narrative(narrative, paragraphs, known_awards)
    if not report.ok:
        narrative, removed = grounding.strip_failed(narrative, report)
        report = report.model_copy(update={"removed_claims": removed})
        breaks += [Break(stage="verify", field="claim", system_of_record=None, found=c, resolution="removed",
                         note="Failed the final citation check.") for c in removed]
    trace.stage("verify", "done", f"{report.passed}/{report.checked} claims verified")

    cited = {c.paragraph_id for r in req.requirements for c in r.citations}
    cited |= {c.paragraph_id for g in gate_results for c in g.citations}
    cited |= {c.paragraph_id for l in decision.lines for c in l.citations}
    cited |= {c.paragraph_id for s in grounding.SECTIONS for cl in getattr(narrative, s) for c in cl.citations}
    sources = {pid: paragraphs[pid] for pid in sorted(cited) if pid in paragraphs}

    award_rows = rules.parse_award_rows(tools.history)
    audit = Audit(
        input_hash=input_hash,
        awards_hash=_hash([award_rows[k] for k in sorted(award_rows)]),
        profile_hash=_hash(rules.skill_text()),
        as_of=as_of.isoformat() if as_of else None,
        award_source=f"{settings.award_source}/{settings.mode}",
        prompt_version=PROMPT_VERSION,
        models={"extract": settings.fast_model, "intel": settings.fast_model, "judge": settings.strong_model},
        cache_hits=llm.cache_hits,
        decided_by_code=len(gate_results) + len(code_lines) + len(fit_lines) + 2,  # + total and recommendation
        decided_by_model=(len(fit.coverage) + len(fit.references) if fit else 0)
        + sum(len(i.awards) for g in (verified.incumbents, verified.adjacent) for i in g),  # labels
        extra={"parser_version": PARSER_VERSION},  # paragraph ids in this run belong to this parser
    )
    trace.emit("orchestrator", "done", summary=f"{decision.recommendation} in {trace.elapsed()}s")
    return RunResult(
        run_id=trace.run_id, facts=facts, opportunity=meta, requirements=req, requirements_grounding=req_report,
        schema_version=SCHEMA_VERSION, intel=verified, fit=fit, decision=decision, narrative=narrative, narrative_grounding=report,
        profile_refs=_profile_refs(profile), breaks=breaks, award_ids_seen=sorted(rules.parse_award_rows(tools.history)), sources=sources, degraded=degraded, audit=audit, elapsed_s=trace.elapsed(), cost=trace.cost(),
        events=trace.events,
    )


async def scan(
    client: Client,
    trace: Trace,
    keywords: str | None = None,
    naics: str | None = None,
    top_k: int = 3,
    concurrency: int = 3,
    llm: LLM | None = None,
) -> tuple[ScreenResult, list[RunResult]]:
    """Search -> cheap screen -> deep triage on the survivors, a few at a time."""
    llm = llm or LLM(trace)
    tools = McpTools(client, trace)
    await tools.load()
    args = {k: v for k, v in {"keywords": keywords, "naics": naics, "limit": 15}.items() if v}
    found = await tools.call_json("orchestrator", "search_opportunities", args)
    found = [f for f in (found if isinstance(found, list) else [found]) if f]
    if found and "error" in found[0]:
        raise RunFailed(found[0].get("kind") or "error",
                        f"SAM.gov search failed: {redact(found[0].get('detail', ''))}. Try again later.")
    if not found:
        return ScreenResult(decisions=[]), []
    screened = rules.screen(found, rules.load_profile())
    picks = [d.notice_id for d in screened.decisions if d.priority == "deep_triage"][:top_k]
    trace.emit("screen", "result", summary=f"{len(picks)} of {len(found)} picked for deep triage")

    sem = asyncio.Semaphore(concurrency)

    async def run(nid: str) -> RunResult | None:
        # each notice gets its own run id, trace and usage, so concurrent runs never mix events or cost
        child = Trace(new_run_id())
        child.echo = trace.echo
        trace.emit("orchestrator", "start", summary=f"{nid} -> run {child.run_id}", notice_id=nid, run_id=child.run_id)
        async with sem:
            try:
                return await triage_one(nid, client, child, llm.fork(child))
            except Exception as exc:  # noqa: BLE001 - one bad opportunity must not sink the batch
                trace.emit("orchestrator", "failed", summary=f"{nid}: {failure_message(exc)}",
                           notice_id=nid, run_id=child.run_id)
                return None

    results = await asyncio.gather(*(run(n) for n in picks))
    return screened, [r for r in results if r is not None]


def save(result: RunResult) -> str:
    settings.runs_dir.mkdir(exist_ok=True)
    path = settings.runs_dir / f"{result.notice_id}-{result.run_id}.json"
    path.write_text(result.model_dump_json(indent=2))
    path.with_suffix(".md").write_text(render_markdown(result))
    return str(path)


RUN_FILE = re.compile(r"^(?P<notice>.+)-(?P<run>\d{8}-\d{6}(?:-[0-9a-f]{6}|-[0-9a-f]{8})?)\.json$")


def new_run_id() -> str:
    """Timestamp for sorting plus a random suffix, so runs started in the same second never collide."""
    return f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"


def _refs(c) -> str:
    refs = list(dict.fromkeys([x.paragraph_id for x in c.citations] + c.award_ids))
    return f" _[{', '.join(refs)}]_" if refs else ""


def _line_refs(l) -> str:
    ids = (list(getattr(l, "requirement_ids", [])) + list(getattr(l, "profile_ids", []))
           + list(getattr(l, "award_ids", [])) + [c.paragraph_id for c in getattr(l, "citations", [])])
    return f" _[{', '.join(dict.fromkeys(ids))}]_" if ids else ""


def _points(l) -> str:
    if l.known:
        return f"{l.score}/{l.max_score}"
    if l.upper is None:
        return f"unknown (0 to {l.max_score})"
    return f"{l.score} to {l.upper} of {l.max_score}"


def _clause(c) -> str:
    return f' ([{c.paragraph_id}] "{c.quote}")' if c else ""


def render_markdown(r: RunResult) -> str:
    d, n, f = r.decision, r.narrative, r.facts
    legacy = ([f"> Legacy result (schema {r.schema_version}): {LEGACY_NOTE[r.schema_version]}", ""]
              if r.legacy else [])
    L = legacy + [
        f"# {f.title}",
        f"`{f.notice_id}` · {f.agency_toptier} · NAICS {f.naics} · due {f.response_deadline} "
        f"({f.days_until_deadline} days)",
        "",
        f"**{d.recommendation.upper().replace('_', ' ')} · "
        f"{d.total if getattr(d, 'total_max', None) in (None, d.total) else f'{d.total} to {d.total_max}'}/100**"
        + (" (capped by a failed gate)" if d.capped else ""),
        n.headline,
        "",
        "## Decision breakdown",
        "| Check | Result | Decided by | Why |",
        "|---|---|---|---|",
    ]
    L += [f"| Gate: {g.gate} | {g.status} | code | {g.reasoning} |" for g in d.gates]
    L += [f"| {l.dimension.replace('_', ' ')} | "
          f"{_points(l)} | "
          f"{l.decided_by.replace('model_labels', 'model labels, code points')} | {l.reasoning}{_line_refs(l)} |"
          for l in d.lines]
    hi = getattr(d, "total_max", None)
    span = f"{d.total} to {hi}" if hi not in (None, d.total) else f"{d.total}"
    L += [f"| **Total** | **{span}/100** | code | 70+ bid, 50 to 69 bid with teaming; "
          "unknown inputs give a range |", ""]
    if r.fit:
        by_id = {x.id: x for x in r.requirements.requirements}
        L += ["## Fit labels (model labeled, code scored)", "| Item | Label | Capability / supports | Why |",
              "|---|---|---|---|"]
        L += [f"| {c.requirement_id}: {by_id[c.requirement_id].text if c.requirement_id in by_id else ''} | "
              f"{c.coverage.replace('_', ' ')} | "
              f"{f'{c.capability_id} {r.profile_refs.get(c.capability_id, chr(32)).strip()}' if c.capability_id else ''}"
              f" | {c.reason} |" for c in r.fit.coverage]
        L += [f"| {x.reference_id}: {r.profile_refs.get(x.reference_id, '')} | {x.relevance.replace('_', ' ')} | "
              f"{', '.join(x.requirement_ids)} | {x.reason} |" for x in r.fit.references]
        L.append("")
    L += ["## Hard constraints",
          f"- Set-aside: {f.set_aside_category or 'none'} (SAM code {f.set_aside_code or 'none'})",
          f"- Facility clearance: {r.requirements.facility_clearance_level}"
          f"{_clause(r.requirements.facility_clearance_evidence)}",
          f"- Personnel clearance: {r.requirements.personnel_clearance_level}"
          f"{_clause(r.requirements.personnel_clearance_evidence)}",
          f"- Hosting: {r.requirements.hosting_level}{_clause(r.requirements.hosting_evidence)}", ""]
    for title, sec in (("What they're buying", n.scope), ("Gaps", n.fit), ("Competition", n.competition)):
        L.append(f"## {title}")
        L += [f"- {'' if c.kind == 'fact' else '_(judgment)_ '}{c.text}{_refs(c)}" for c in sec]
        L.append("")
    groups = [("Same work", r.intel.incumbents), ("Adjacent (not priced)", r.intel.adjacent),
              ("Unclassified", r.intel.unclassified), ("Unrelated", r.intel.unrelated)]
    if any(g for _, g in groups):
        L += ["| Recipient | Label | Award | Amount | Why |", "|---|---|---|---|---|"]
        L += [f"| {i.name} | {label} | {a.award_id} | "
              f"{'n/a' if a.amount_usd is None else f'${a.amount_usd:,.0f}'} | {a.reason} |"
              for label, g in groups for i in g for a in i.awards]
        L.append("")
    sample = getattr(r.intel, "price_sample", [])
    L.append("Price sample: " + (", ".join(f"{p.award_id} (${p.amount_usd:,.0f})" for p in sample)
                                 + f"; median ${r.intel.comparable_median_usd:,.0f}" if sample else "none; value unknown"))
    L.append("")
    if r.breaks:
        L += ["## Breaks", "| Stage | Field | System of record | Found | Resolution |", "|---|---|---|---|---|"]
        L += [f"| {b.stage} | {b.field} | {b.system_of_record} | {b.found} | {b.resolution} |" for b in r.breaks]
        L.append("")
    L += ["## Next steps"] + [f"- {s}" for s in n.next_steps] + [""]
    L += ["## Open questions"] + [f"- {q}" for q in n.open_questions] + [""]
    g, a = r.narrative_grounding, r.audit
    counts = (f"Facts {g.facts_supported}/{g.facts} verified · {g.judgments} judgments" if r.schema_version >= 2
              else f"Grounding {g.passed}/{g.checked}")
    L.append(f"---\nRun {r.run_id} · {counts} · {len(g.removed_claims)} removed · "
             f"fallbacks: {', '.join(r.degraded) or 'none'} · "
             f"{a.decided_by_code} decisions by code, {a.decided_by_model} "
             f"{'by model' if r.schema_version < 2 else 'labels by model'} · input {a.input_hash} · "
             f"prompts {a.prompt_version} · {r.elapsed_s}s")
    return "\n".join(L)


def dumps_event(event: dict[str, Any]) -> str:
    return json.dumps(event, default=str)
