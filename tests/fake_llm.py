"""Scripted stand-in for AsyncAnthropic so the full pipeline runs in tests without an API key.

It answers based on which submit schema the agent asked for, and for the intel
agent it makes one real MCP tool call before submitting, so the tool loop and
the MCP round trip are exercised for real.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any

_ids = itertools.count(1)


def _block(name: str, data: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=f"toolu_{next(_ids)}", name=name, input=data)


def _json(data: dict[str, Any]) -> SimpleNamespace:
    import json

    usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_read_input_tokens=0)
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(data))], usage=usage, stop_reason="end_turn")


_BY_FIELD = {"requirements": "RequirementsExtraction", "gates": "FitAssessment", "sections": "BidMemo",
             "decisions": "ScreenResult", "likely_incumbents": "CompetitiveIntel"}


def _resp(*blocks: SimpleNamespace) -> SimpleNamespace:
    usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_read_input_tokens=0)
    return SimpleNamespace(content=list(blocks), usage=usage, stop_reason="tool_use")


def c(pid: str, quote: str) -> dict[str, str]:
    return {"paragraph_id": pid, "quote": quote}


REQUIREMENTS = {
    "scope_summary": "VA wants its benefits analytics platform modernized, reconciliation automated, and governed LLM query over approved data.",
    "set_aside": "Total Small Business",
    "naics": "541512",
    "facility_clearance": "none",
    "personnel_clearance": "Tier 2 (Moderate Risk) background investigation",
    "hosting_compliance": "FedRAMP High (VA Enterprise Cloud)",
    "period_of_performance": "12-month base plus two 12-month options",
    "response_deadline": "2027-01-08",
    "evaluation_basis": "Best value; technical approach significantly more important than price",
    "requirements": [
        {"id": "R1", "category": "technical", "text": "Automate record-level reconciliation with a full audit trail.",
         "citations": [c("pws#p5", "detect, classify, and route record-level mismatches")]},
        {"id": "R2", "category": "technical", "text": "Event-driven pipelines processing 20M+ records per day with lineage.",
         "citations": [c("pws#p4", "processing at least 20 million records per day")]},
        {"id": "R3", "category": "security", "text": "Operate at FedRAMP High inside VA Enterprise Cloud.",
         "citations": [c("pws#p8", "All systems shall operate within the VA Enterprise Cloud at FedRAMP High")]},
    ],
    "ambiguities": ["Which LLMs are already approved inside VA Enterprise Cloud?"],
}

INTEL = {
    "likely_incumbents": [
        {"name": "Northwind Federal Solutions LLC (fictional)", "award_ids": ["DEMO-36C10X21F0091"],
         "total_value_usd": 18400000, "relevance": "Runs the current benefits analytics warehouse"}
    ],
    "comparable_award_low_usd": 3100000,
    "comparable_award_high_usd": 18400000,
    "searches_run": ["VA + 541512 + reconciliation"],
    "notes": "Northwind holds both the warehouse O&M and prior reconciliation work.",
}

FIT = {
    "gates": [
        {"gate": "eligibility", "status": "pass", "reasoning": "Small business set-aside", "requirement_ids": []},
        {"gate": "naics", "status": "pass", "reasoning": "Registered under 541512"},
        {"gate": "clearance", "status": "pass", "reasoning": "Tier 2 only, no FCL", "requirement_ids": ["R3"]},
        {"gate": "timeline", "status": "pass", "reasoning": "32 days left"},
    ],
    "dimensions": [
        {"dimension": "technical_match", "score": 36, "max_score": 40, "requirement_ids": ["R1", "R2"], "reasoning": "Core strength"},
        {"dimension": "past_performance", "score": 14, "max_score": 25, "reasoning": "Commercial, not federal prime"},
        {"dimension": "compliance_readiness", "score": 7, "max_score": 15, "requirement_ids": ["R3"], "reasoning": "No FedRAMP High yet"},
        {"dimension": "scale_and_value", "score": 9, "max_score": 10, "reasoning": "Within range"},
        {"dimension": "competitive_position", "score": 5, "max_score": 10, "reasoning": "Entrenched incumbent"},
    ],
    "total_score": 99,  # deliberately wrong; enforce_rubric recomputes it
    "recommendation": "bid",
    "gaps": ["FedRAMP High delivery experience"],
    "teaming_suggestions": ["Team with a FedRAMP High experienced prime"],
}


def memo(bad: bool) -> dict[str, Any]:
    quote = "replace manual reconciliation with automated, auditable pipelines"
    return {
        "headline": "Bid with a teaming partner: strong technical fit, FedRAMP High gap.",
        "recommendation": "bid",  # deliberately wrong; orchestrator forces the scorer's call
        "score": 0,
        "sections": [
            {"title": "What they're buying", "claims": [
                {"text": "VA wants automated, auditable reconciliation.", "kind": "fact",
                 "citations": [c("pws#p3", "replace manual reconcilation with spreadsheets" if bad else quote)]},
            ]},
            {"title": "Competition", "claims": [
                {"text": "Northwind runs the current warehouse.", "kind": "fact", "award_ids": ["DEMO-36C10X21F0091"]},
                {"text": "The reconciliation work plays to our strengths.", "kind": "judgment"},
            ]},
        ],
        "open_questions": ["Which LLMs are approved in VA Enterprise Cloud?"],
    }


REQUIREMENTS_2 = {
    "scope_summary": "Army wants structured cabling and fiber installed in a SCIF at Redstone Arsenal.",
    "set_aside": "8(a) Set-Aside", "naics": "238210",
    "facility_clearance": "TOP SECRET facility clearance", "personnel_clearance": "TS/SCI",
    "hosting_compliance": None, "period_of_performance": "120 calendar days",
    "response_deadline": "2026-12-22", "evaluation_basis": None,
    "requirements": [
        {"id": "R1", "category": "security", "text": "TOP SECRET facility clearance at award.",
         "citations": [c("sow#p3", "The Contractor shall possess a TOP SECRET Facility Clearance (FCL) at the time of award")]},
        {"id": "R2", "category": "technical", "text": "Install Cat 6A copper and single-mode fiber in a SCIF.",
         "citations": [c("sow#p2", "install Category 6A copper cabling, single-mode fiber backbone")]},
    ],
    "ambiguities": [],
}
INTEL_2 = {"likely_incumbents": [], "comparable_award_low_usd": None, "comparable_award_high_usd": None,
           "searches_run": ["Army + 238210"], "notes": "Not relevant to our capabilities."}
FIT_2 = {
    "gates": [
        {"gate": "eligibility", "status": "fail", "reasoning": "8(a) set-aside; company is not 8(a)"},
        {"gate": "naics", "status": "fail", "reasoning": "Not registered under 238210"},
        {"gate": "clearance", "status": "fail", "reasoning": "Needs TS FCL", "requirement_ids": ["R1"]},
        {"gate": "timeline", "status": "pass", "reasoning": "15 days"},
    ],
    "dimensions": [{"dimension": "technical_match", "score": 2, "max_score": 40, "reasoning": "Cabling is outside scope"}],
    "total_score": 2, "recommendation": "no_bid", "gaps": ["8(a)", "FCL", "cabling"], "teaming_suggestions": [],
}
MEMO_2 = {
    "headline": "No bid: 8(a) set-aside and a TOP SECRET facility clearance we don't have.",
    "recommendation": "no_bid", "score": 2,
    "sections": [{"title": "Hard constraints", "claims": [
        {"text": "A TS facility clearance is required at award.", "kind": "fact",
         "citations": [c("sow#p3", "TOP SECRET Facility Clearance (FCL) at the time of award")]}]}],
    "open_questions": [],
}


class FakeMessages:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.writer_calls = 0

    async def create(self, **kw: Any) -> SimpleNamespace:
        self.calls.append(kw)
        # mirror the real API: forced tool_choice is rejected on current models
        assert kw.get("tool_choice", {}).get("type") not in {"tool", "any"}, "forced tool_choice not supported"
        if "output_config" in kw:
            props = kw["output_config"]["format"]["schema"]["properties"]
            schema = next(v for k, v in _BY_FIELD.items() if k in props)
            assert "tools" not in kw
        else:
            schema = kw["tools"][-1]["input_schema"]["title"]
        first_msg = str(kw["messages"][0]["content"])
        second = "DEMO-0002" in first_msg or "238210" in first_msg

        if schema == "CompetitiveIntel":
            if second:
                return _resp(_block("submit", INTEL_2))
            already_searched = any(
                isinstance(m["content"], list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
                for m in kw["messages"]
            )
            if not already_searched:
                return _resp(_block("search_awards", {"agency": "Department of Veterans Affairs", "naics": "541512"}))
            return _resp(_block("submit", INTEL))
        if schema == "RequirementsExtraction":
            return _json(REQUIREMENTS_2 if second else REQUIREMENTS)
        if schema == "FitAssessment":
            return _json(FIT_2 if second else FIT)
        if schema == "BidMemo":
            if second:
                return _json(MEMO_2)
            self.writer_calls += 1
            return _json(memo(bad=self.writer_calls == 1))
        if schema == "ScreenResult":
            return _json({"decisions": [
                {"notice_id": "DEMO-0001", "priority": "deep_triage", "reason": "Data + AI, small business"},
                {"notice_id": "DEMO-0002", "priority": "skip", "reason": "8(a) and TS facility clearance"},
            ]})
        raise AssertionError(f"unexpected schema {schema}")


class FakeAnthropic:
    def __init__(self) -> None:
        self.messages = FakeMessages()
