import json

import pytest
from mcp import Client

from fake_llm import FakeAnthropic
from triage import orchestrator
from triage.agents.fit import enforce_rubric
from triage.agents.grounding import check_memo, quote_found, strip_failed
from triage.llm import LLM
from triage.mcp_server import server
from triage.schemas import BidMemo, FitAssessment
from triage.trace import Trace

import fake_llm


# ---------- MCP server ----------
async def test_mcp_tools_and_documents():
    async with Client(server) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert {"search_opportunities", "get_opportunity", "read_document", "search_awards"} <= names

        opp = json.loads((await c.call_tool("get_opportunity", {"notice_id": "DEMO-0001"})).content[0].text)
        assert opp["naicsCode"] == "541512"
        assert {d["doc_id"] for d in opp["documents"]} == {"desc", "pws"}

        text = (await c.call_tool("read_document", {"notice_id": "DEMO-0001", "doc_id": "pws"})).content[0].text
        assert "[pws#p5] 3.2 Automated Reconciliation." in text


async def test_mcp_award_search_filters():
    async with Client(server) as c:
        res = await c.call_tool("search_awards", {"agency": "Department of Veterans Affairs", "keywords": ["reconciliation"]})
        rows = [json.loads(b.text) for b in res.content]
        assert [r["Award ID"] for r in rows] == ["DEMO-36C10X22F0177"]


async def test_unknown_opportunity_returns_error_not_crash():
    async with Client(server) as c:
        out = json.loads((await c.call_tool("get_opportunity", {"notice_id": "NOPE"})).content[0].text)
        assert "error" in out


# ---------- grounding ----------
def test_quote_matching():
    para = "The Contractor shall migrate existing batch ETL jobs to an event-driven architecture."
    assert quote_found("migrate existing batch ETL jobs", para)
    assert quote_found("migrate existing batch  ETL jobs.", para)  # whitespace / trailing period
    assert not quote_found("move old batch jobs to streaming", para)  # paraphrase is rejected


def test_memo_check_flags_and_strips():
    memo = BidMemo.model_validate(fake_llm.memo(bad=True))
    memo.sections[1].claims[0].award_ids = ["MADE-UP-1"]
    paragraphs = {"pws#p3": "The Contractor shall ... replace manual reconciliation with automated, auditable pipelines ..."}
    report = check_memo(memo, paragraphs, known_award_ids={"DEMO-36C10X21F0091"})
    problems = " ".join(i.problem for i in report.issues)
    assert "quote not found" in problems and "never returned" in problems
    cleaned, removed = strip_failed(memo, report)
    assert len(removed) == 2
    assert all(c.kind == "judgment" for s in cleaned.sections for c in s.claims)


# ---------- rubric ----------
def test_rubric_enforced_in_code():
    fit = FitAssessment.model_validate(fake_llm.FIT)
    assert enforce_rubric(fit).total_score == 71 and enforce_rubric(fit).recommendation == "bid"
    failed = fit.model_copy(deep=True)
    failed.gates[2].status = "fail"
    out = enforce_rubric(failed)
    assert out.recommendation == "no_bid" and out.total_score == 20


# ---------- full pipeline ----------
async def test_end_to_end_pipeline_with_scripted_llm():
    trace = Trace("test")
    fake = FakeAnthropic()
    async with orchestrator.connect(in_process=True) as client:
        result = await orchestrator.triage_one("DEMO-0001", client, trace, LLM(trace, fake))

    assert result.requirements_grounding.passed == result.requirements_grounding.checked == 3
    assert result.revisions == 1  # first draft had a misquoted citation
    assert result.memo_grounding.ok and not result.memo_grounding.removed_claims
    assert result.memo.recommendation == "bid" and result.memo.score == 71  # scorer owns the call
    tools_called = [e["tool"] for e in result.events if e["kind"] == "tool_call"]
    assert "search_awards" in tools_called  # the intel agent chose to search
    assert "## Competition" in orchestrator.render_markdown(result)


async def test_scan_screens_then_triages():
    trace = Trace("scan")
    async with orchestrator.connect(in_process=True) as client:
        screened, results = await orchestrator.scan(client, trace, keywords=None, llm=LLM(trace, FakeAnthropic()))
    assert [r.notice_id for r in results] == ["DEMO-0001"]


@pytest.mark.parametrize("notice_id", ["DEMO-0001"])
async def test_stdio_transport(notice_id):
    """Same server, launched as a real subprocess over stdio."""
    async with orchestrator.connect() as client:
        out = await client.call_tool("get_opportunity", {"notice_id": notice_id})
        assert notice_id in out.content[0].text
