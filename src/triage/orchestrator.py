"""Orchestrator: the MCP client that runs one opportunity through eight stages.

Built like a reconciliation pipeline. Code owns every step that structured data can
answer; the model is used only where the input is free text or the output is a
judgment, and everything it returns is checked before the next stage sees it.

    1 ingest     code    MCP get_opportunity + read_document
    2 normalize  code    SAM.gov metadata -> typed Facts (system of record)
    3 extract    model   PWS text -> typed requirements with cited quotes
    4 reconcile  code    verify every citation; compare extracted fields to Facts; log breaks
    5 enrich     both    baseline award search (code) + intel agent (model) -> verify ids, recompute $ (code)
    6 score      both    gates, compliance, scale (code) + 3 judgment scores (model) -> total, rec (code)
    7 write      model   narrative only; tables are rendered by code
    8 verify     code    grounding check, one revision, fail closed
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, AsyncIterator

from mcp import Client
from mcp.client.stdio import StdioServerParameters
from pydantic import BaseModel

from triage import rules
from triage.agents import extractor, grounding, intel, judge, screen, writer
from triage.config import REPO_ROOT, settings
from triage.llm import LLM, PROMPT_VERSION, McpTools
from triage.schemas import (
    Audit,
    Break,
    Decision,
    Facts,
    ModelScores,
    Narrative,
    RequirementsExtraction,
    ScreenResult,
    VerifiedIntel,
)
from triage.trace import Trace

PARA_LINE = re.compile(r"^\[([^\]]+#p\d+)\] (.*)$", re.M)

STAGES = [
    ("ingest", "code"), ("normalize", "code"), ("extract", "model"), ("reconcile", "code"),
    ("enrich", "code + model"), ("score", "code + model"), ("write", "model"), ("verify", "code"),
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


class RunResult(BaseModel):
    run_id: str
    facts: Facts
    opportunity: dict[str, Any]
    requirements: RequirementsExtraction
    requirements_grounding: grounding.GroundingReport
    intel: VerifiedIntel
    model_scores: ModelScores | None
    decision: Decision
    narrative: Narrative
    narrative_grounding: grounding.GroundingReport
    first_draft_grounding: grounding.GroundingReport
    breaks: list[Break]
    degraded: list[str]  # model stages that failed and used a deterministic fallback
    revisions: int
    audit: Audit
    elapsed_s: float
    cost: dict[str, Any]
    events: list[dict[str, Any]]

    @property
    def notice_id(self) -> str:
        return self.facts.notice_id


async def _guarded(trace: Trace, stage: str, coro: Any, fallback: Any, breaks: list[Break], degraded: list[str]):
    """Run a model step. If it still fails after the SDK's retries, use the deterministic fallback,
    log a break, and keep going. The run never dies because one model call did."""
    try:
        return await coro
    except Exception as exc:  # noqa: BLE001 - any model failure takes the same safe path
        trace.emit(stage, "fallback", summary=f"{type(exc).__name__}: {str(exc)[:160]}")
        breaks.append(Break(stage=stage, field="model_step", system_of_record=None, found=type(exc).__name__,
                            resolution="needs_review",
                            note=f"Model step failed; used the deterministic fallback. {str(exc)[:200]}"))
        degraded.append(stage)
        return fallback()


async def triage_one(notice_id: str, client: Client, trace: Trace, llm: LLM | None = None) -> RunResult:
    llm = llm or LLM(trace)
    tools = McpTools(client, trace)
    await tools.load()
    profile = rules.load_profile()
    breaks: list[Break] = []
    degraded: list[str] = []

    # 1 ingest ------------------------------------------------------------
    trace.stage("ingest", "start")
    opp = await tools.call_json("orchestrator", "get_opportunity", {"notice_id": notice_id})
    if "error" in opp:
        raise RuntimeError(f"{opp['error']}: {opp['detail']}")
    doc_texts = [
        await tools.call("orchestrator", "read_document", {"notice_id": notice_id, "doc_id": d["doc_id"]})
        for d in opp["documents"]
    ]
    documents = "\n\n".join(doc_texts)
    paragraphs = {pid: text for t in doc_texts for pid, text in PARA_LINE.findall(t)}
    meta = {k: v for k, v in opp.items() if k != "documents"}
    input_hash = hashlib.sha256(json.dumps([meta, documents], sort_keys=True).encode()).hexdigest()[:16]
    trace.stage("ingest", "done", f"{len(opp['documents'])} documents, {len(paragraphs)} paragraphs")

    # 2 normalize ---------------------------------------------------------
    facts = rules.normalize(meta)
    trace.stage("normalize", "done", f"set-aside {facts.set_aside_category or 'none'}, NAICS {facts.naics}, "
                                     f"{facts.days_until_deadline} days left")

    # 3 extract (model), with the code half of enrich running alongside ----
    trace.stage("extract", "start")
    baseline_args = {k: v for k, v in {"agency": facts.agency_toptier, "naics": facts.naics}.items() if v}

    async def baseline() -> str:
        return await tools.call("orchestrator", "search_awards", baseline_args | {"limit": 15})

    req, baseline_text = await asyncio.gather(
        _guarded(trace, "extract", extractor.extract(llm, meta, documents), rules.empty_extraction, breaks, degraded),
        baseline(),
    )
    trace.stage("extract", "done", f"{len(req.requirements)} requirements")

    # 4 reconcile ---------------------------------------------------------
    req, req_report, cite_breaks = grounding.check_extraction(req, paragraphs)
    field_breaks = rules.reconcile(facts, req)
    breaks += cite_breaks + field_breaks
    trace.stage("reconcile", "done", f"{req_report.passed}/{req_report.checked} citations verified, "
                                     f"{len(cite_breaks) + len(field_breaks)} breaks")

    # 5 enrich ------------------------------------------------------------
    trace.stage("enrich", "start")
    scope_hint = next((t for pid, t in paragraphs.items() if pid.startswith("desc#")), facts.title)
    raw_intel = await _guarded(
        trace, "enrich", intel.investigate(llm, tools, meta, scope_hint, baseline_text),
        lambda: rules.fallback_intel(rules.parse_award_rows(tools.history)), breaks, degraded,
    )
    verified, intel_breaks = rules.verify_intel(raw_intel, rules.parse_award_rows(tools.history))
    breaks += intel_breaks
    trace.stage("enrich", "done", f"{len(verified.incumbents)} incumbents from {verified.awards_seen} awards, "
                                  f"{len(intel_breaks)} removed")

    # 6 score -------------------------------------------------------------
    trace.stage("score", "start")
    gate_results = rules.gates(facts, req, profile)
    compliance = (rules.not_scored("compliance_readiness", "Not scored: the documents could not be read.")
                  if "extract" in degraded else rules.compliance_score(req, profile))
    code_lines = [compliance, rules.scale_score(verified, profile)]
    ms = None
    if "extract" not in degraded:  # no requirements means nothing to judge
        ms = await _guarded(trace, "score", judge.judge(llm, req, verified, gate_results, code_lines),
                            lambda: None, breaks, degraded)
    model_lines, clamp_breaks = rules.clamp_model_scores(ms) if ms else ([], [])
    breaks += clamp_breaks
    decision = rules.decide(gate_results, code_lines + model_lines, ms)
    trace.stage("score", "done", f"{decision.recommendation} ({decision.total}/100)"
                                 + (", borderline" if decision.borderline else ""))

    # 7 write -------------------------------------------------------------
    trace.stage("write", "start")
    known_awards = set(rules.parse_award_rows(tools.history))
    narrative = await _guarded(
        trace, "write", writer.write(llm, facts, documents, req, verified, decision),
        lambda: rules.fallback_narrative(facts, req, verified, decision), breaks, degraded,
    )
    trace.stage("write", "done", f"{sum(len(getattr(narrative, s)) for s in grounding.SECTIONS)} claims")

    # 8 verify ------------------------------------------------------------
    trace.stage("verify", "start")
    report = first_report = grounding.check_narrative(narrative, paragraphs, known_awards)
    revisions = 0
    if not report.ok:
        revisions = 1
        trace.emit("verify", "revise", summary=f"{len(report.issues)} unverified claims sent back to the writer")
        draft = narrative
        narrative = await _guarded(
            trace, "verify", writer.revise(llm, facts, documents, req, verified, decision, draft, report),
            lambda: draft, breaks, degraded,
        )
        report = grounding.check_narrative(narrative, paragraphs, known_awards)
        if not report.ok:
            narrative, removed = grounding.strip_failed(narrative, report)
            report = report.model_copy(update={"removed_claims": removed})
            breaks += [Break(stage="verify", field="claim", system_of_record=None, found=c, resolution="removed",
                             note="Could not be verified after one revision.") for c in removed]
    trace.stage("verify", "done", f"{report.passed}/{report.checked} claims verified, {revisions} revision(s)")

    audit = Audit(
        input_hash=input_hash,
        prompt_version=PROMPT_VERSION,
        models={"extract": settings.fast_model, "intel": settings.fast_model, "judge": settings.fast_model,
                "write": settings.strong_model},
        cache_hits=llm.cache_hits,
        decided_by_code=len(gate_results) + len(code_lines) + 2,  # + total and recommendation
        decided_by_model=len(model_lines),
    )
    trace.emit("orchestrator", "done", summary=f"{decision.recommendation} in {trace.elapsed()}s")
    return RunResult(
        run_id=trace.run_id, facts=facts, opportunity=meta, requirements=req, requirements_grounding=req_report,
        intel=verified, model_scores=ms, decision=decision, narrative=narrative, narrative_grounding=report,
        first_draft_grounding=first_report, breaks=breaks, degraded=degraded, revisions=revisions, audit=audit, elapsed_s=trace.elapsed(), cost=trace.cost(),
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
    if not found:
        return ScreenResult(decisions=[]), []
    screened = await screen.screen(llm, found)
    picks = [d.notice_id for d in screened.decisions if d.priority == "deep_triage"][:top_k]
    trace.emit("screener", "result", summary=f"{len(picks)} of {len(found)} picked for deep triage")

    sem = asyncio.Semaphore(concurrency)

    async def run(nid: str) -> RunResult:
        async with sem:
            return await triage_one(nid, client, trace, llm)

    return screened, list(await asyncio.gather(*(run(n) for n in picks)))


def save(result: RunResult) -> str:
    settings.runs_dir.mkdir(exist_ok=True)
    path = settings.runs_dir / f"{result.notice_id}-{result.run_id}.json"
    path.write_text(result.model_dump_json(indent=2))
    path.with_suffix(".md").write_text(render_markdown(result))
    return str(path)


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _refs(c) -> str:
    refs = list(dict.fromkeys([x.paragraph_id for x in c.citations] + c.award_ids))
    return f" _[{', '.join(refs)}]_" if refs else ""


def render_markdown(r: RunResult) -> str:
    d, n, f = r.decision, r.narrative, r.facts
    L = [
        f"# {f.title}",
        f"`{f.notice_id}` · {f.agency_toptier} · NAICS {f.naics} · due {f.response_deadline} "
        f"({f.days_until_deadline} days)",
        "",
        f"**{d.recommendation.upper().replace('_', ' ')} · {d.total}/100**"
        + (" (capped by a failed gate)" if d.capped else ""),
        n.headline,
        "",
        "## Decision breakdown",
        "| Check | Result | Decided by | Why |",
        "|---|---|---|---|",
    ]
    L += [f"| Gate: {g.gate} | {g.status} | code | {g.reasoning} |" for g in d.gates]
    L += [f"| {l.dimension.replace('_', ' ')} | {l.score}/{l.max_score} | {l.decided_by} | {l.reasoning} |"
          for l in d.lines]
    L += [f"| **Total** | **{d.total}/100** | code | 70+ bid, 50 to 69 bid with teaming |", ""]
    L += ["## Hard constraints",
          f"- Set-aside: {f.set_aside_category or 'none'} (SAM code {f.set_aside_code or 'none'})",
          f"- Facility clearance: {r.requirements.facility_clearance_level}; personnel: "
          f"{r.requirements.personnel_clearance_level}; hosting: {r.requirements.hosting_level}", ""]
    for title, sec in (("What they're buying", n.scope), ("Fit and gaps", n.fit), ("Competition", n.competition)):
        L.append(f"## {title}")
        L += [f"- {'' if c.kind == 'fact' else '_(judgment)_ '}{c.text}{_refs(c)}" for c in sec]
        L.append("")
    if r.intel.incumbents:
        L += ["| Incumbent | Awards | Total (computed) |", "|---|---|---|"]
        L += [f"| {i.name} | {', '.join(a.award_id for a in i.awards)} | ${i.total_usd:,.0f} |"
              for i in r.intel.incumbents]
        L.append("")
    if r.breaks:
        L += ["## Breaks", "| Stage | Field | System of record | Found | Resolution |", "|---|---|---|---|---|"]
        L += [f"| {b.stage} | {b.field} | {b.system_of_record} | {b.found} | {b.resolution} |" for b in r.breaks]
        L.append("")
    L += ["## Next steps"] + [f"- {s}" for s in n.next_steps] + [""]
    L += ["## Open questions"] + [f"- {q}" for q in n.open_questions] + [""]
    g, a = r.narrative_grounding, r.audit
    L.append(f"---\nGrounding {g.passed}/{g.checked} · {r.revisions} revision(s) · {len(g.removed_claims)} removed · "
             f"{a.decided_by_code} decisions by code, {a.decided_by_model} by model · input {a.input_hash} · "
             f"prompts {a.prompt_version} · {r.elapsed_s}s")
    return "\n".join(L)


def dumps_event(event: dict[str, Any]) -> str:
    return json.dumps(event, default=str)
