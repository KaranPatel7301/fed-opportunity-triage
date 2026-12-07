"""Orchestrator: the MCP client that runs the agents for one opportunity (or a batch).

Flow for one opportunity:

    MCP get_opportunity + read_document          (deterministic, no LLM)
        |
        +--> extractor  (Sonnet, structured)     \\  run in parallel
        +--> intel      (Sonnet, MCP tool loop)  /
        |
    grounding check on extracted requirements    (code)
        |
    fit scorer  (Sonnet + capability-fit skill, rubric enforced in code)
        |
    memo writer (Opus) -> grounding check -> one revision -> fail closed
"""

from __future__ import annotations

import asyncio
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

from triage.agents import extractor, fit, grounding, intel, screen, writer
from triage.config import REPO_ROOT, settings
from triage.llm import LLM, McpTools
from triage.schemas import BidMemo, CompetitiveIntel, FitAssessment, RequirementsExtraction, ScreenResult
from triage.trace import Trace

PARA_LINE = re.compile(r"^\[([^\]]+#p\d+)\] (.*)$", re.M)
AWARD_ID = re.compile(r'"Award ID":\s*"([^"]+)"')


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
    notice_id: str
    opportunity: dict[str, Any]
    requirements: RequirementsExtraction
    requirements_grounding: grounding.GroundingReport
    intel: CompetitiveIntel
    fit: FitAssessment
    memo: BidMemo
    memo_grounding: grounding.GroundingReport
    revisions: int
    elapsed_s: float
    cost: dict[str, Any]
    events: list[dict[str, Any]]


async def triage_one(
    notice_id: str,
    client: Client,
    trace: Trace,
    llm: LLM | None = None,
) -> RunResult:
    llm = llm or LLM(trace)
    tools = McpTools(client, trace)
    await tools.load()

    # 1. gather data through MCP
    trace.emit("orchestrator", "step", summary=f"fetching {notice_id}")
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

    # 2. extraction and competitive intel are independent, so they run concurrently
    trace.emit("orchestrator", "step", summary="extractor + intel in parallel")
    scope_hint = next((t for pid, t in paragraphs.items() if pid.startswith("desc#")), opp["title"])
    req, intel_out = await asyncio.gather(
        extractor.extract(llm, meta, documents),
        intel.investigate(llm, tools, meta, scope_hint),
    )
    req_report = grounding.check_extraction(req, paragraphs)
    trace.emit("grounding", "check", summary=f"requirements: {req_report.passed}/{req_report.checked} citations verified")

    # 3. fit scoring with the skill
    trace.emit("orchestrator", "step", summary="fit scoring")
    fit_out = await fit.score(llm, req, intel_out, meta.get("daysUntilDeadline"))
    trace.emit("fit", "result", summary=f"{fit_out.recommendation} ({fit_out.total_score}/100)")

    # 4. memo, verified in code, one revision, then fail closed
    known_awards = {a for name, _, text in tools.history if name == "search_awards" for a in AWARD_ID.findall(text)}
    memo = await writer.write(llm, meta, documents, req, intel_out, fit_out)
    report = grounding.check_memo(memo, paragraphs, known_awards)
    trace.emit("grounding", "check", summary=f"memo: {report.passed}/{report.checked} claims verified")
    revisions = 0
    if not report.ok:
        revisions = 1
        memo = await writer.revise(llm, meta, documents, req, intel_out, fit_out, memo, report)
        report = grounding.check_memo(memo, paragraphs, known_awards)
        trace.emit("grounding", "check", summary=f"after revision: {report.passed}/{report.checked} verified")
        if not report.ok:
            memo, removed = grounding.strip_failed(memo, report)
            report = report.model_copy(update={"removed_claims": removed})
            trace.emit("grounding", "removed", summary=f"removed {len(removed)} unverified claims")

    # the scorer owns the decision; the writer may not change it
    memo = memo.model_copy(update={"recommendation": fit_out.recommendation, "score": fit_out.total_score})
    trace.emit("orchestrator", "done", summary=f"{fit_out.recommendation} in {trace.elapsed()}s")

    return RunResult(
        run_id=trace.run_id,
        notice_id=notice_id,
        opportunity=meta,
        requirements=req,
        requirements_grounding=req_report,
        intel=intel_out,
        fit=fit_out,
        memo=memo,
        memo_grounding=report,
        revisions=revisions,
        elapsed_s=trace.elapsed(),
        cost=trace.cost(),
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
    found = found if isinstance(found, list) else [found]
    found = [f for f in found if f]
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


def render_markdown(r: RunResult) -> str:
    m = r.memo
    lines = [
        f"# {r.opportunity.get('title')}",
        f"`{r.notice_id}` · {r.opportunity.get('agency')} · due {r.opportunity.get('responseDeadLine')}",
        "",
        f"**{m.recommendation.upper().replace('_', ' ')} ({m.score}/100).** {m.headline}",
        "",
    ]
    for s in m.sections:
        lines.append(f"## {s.title}")
        for c in s.claims:
            refs = list(dict.fromkeys([c_.paragraph_id for c_ in c.citations] + c.award_ids))
            tag = f" _[{', '.join(refs)}]_" if refs else ""
            lines.append(f"- {c.text}{tag}")
        lines.append("")
    if m.open_questions:
        lines += ["## Open questions"] + [f"- {q}" for q in m.open_questions] + [""]
    g = r.memo_grounding
    lines.append(
        f"---\nGrounding: {g.passed}/{g.checked} claims verified, {r.revisions} revision(s), "
        f"{len(g.removed_claims)} removed. Run {r.run_id}, {r.elapsed_s}s."
    )
    return "\n".join(lines)


def dumps_event(event: dict[str, Any]) -> str:
    return json.dumps(event, default=str)
