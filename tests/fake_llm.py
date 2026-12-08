"""Scripted stand-in for AsyncAnthropic so the whole pipeline runs in tests without an API key.

It behaves like the real API where it matters: forced tool_choice is rejected,
structured calls come back as JSON text, and the intel agent makes one real MCP
tool call before submitting, so the MCP round trip and tool loop run for real.
Some outputs are wrong on purpose (a fabricated quote, an unknown award id, an
out-of-range score) so the tests prove the code-side checks catch them.
"""

from __future__ import annotations

import itertools
import json
from types import SimpleNamespace
from typing import Any

_ids = itertools.count(1)
_USAGE = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_read_input_tokens=0)


def _block(name: str, data: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=f"toolu_{next(_ids)}", name=name, input=data)


def _tool(*blocks: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(content=list(blocks), usage=_USAGE, stop_reason="tool_use")


def _json(data: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(data))], usage=_USAGE,
                           stop_reason="end_turn")


def c(pid: str, quote: str) -> dict[str, str]:
    return {"paragraph_id": pid, "quote": quote}


REQUIREMENTS = {
    "scope_summary": "VA wants its benefits analytics platform modernized, reconciliation automated, and governed LLM query.",
    "set_aside_text": "Total Small Business Set-Aside",
    "naics": "541512",
    "response_deadline": "2027-01-08",
    "facility_clearance_level": "none",
    "facility_clearance_evidence": c("pws#p8", "No facility clearance is required."),
    "personnel_clearance_level": "public_trust",
    "personnel_clearance_evidence": c("pws#p8", "favorably adjudicated Tier 2 (Moderate Risk) background investigation"),
    "hosting_level": "fedramp_high",
    "hosting_evidence": c("pws#p8", "All systems shall operate within the VA Enterprise Cloud at FedRAMP High"),
    "evaluation_basis": "Best value; technical approach significantly more important than price",
    "requirements": [
        {"id": "R1", "category": "technical", "text": "Automate record-level reconciliation with a full audit trail.",
         "citations": [c("pws#p5", "detect, classify, and route record-level mismatches")]},
        {"id": "R2", "category": "technical", "text": "Event-driven pipelines processing 20M+ records per day.",
         "citations": [c("pws#p4", "processing at least 20 million records per day")]},
        {"id": "R3", "category": "security", "text": "Operate at FedRAMP High inside VA Enterprise Cloud.",
         "citations": [c("pws#p8", "All systems shall operate within the VA Enterprise Cloud at FedRAMP High")]},
        {"id": "R4", "category": "other", "text": "A made-up requirement with a fabricated quote.",
         "citations": [c("pws#p3", "the contractor shall provide a blockchain ledger")]},
    ],
    "ambiguities": ["Which LLMs are already approved inside VA Enterprise Cloud?"],
}

INTEL = {
    "candidates": [
        {"award_id": "DEMO-36C10X21F0091", "label": "same_work", "reason": "Benefits analytics warehouse and batch ETL."},
        {"award_id": "MADE-UP-999", "label": "same_work", "reason": "Invented id: must be dropped."},
        {"award_id": "DEMO-36C10X22F0177", "label": "same_work", "reason": "Reconciliation tooling for benefits data."},
        {"award_id": "DEMO-36C10X24F0310", "label": "adjacent", "reason": "GenAI pilot, not platform modernization."},
    ],
    "searches_run": ["VA + 541512 + reconciliation"],
    "confidence": "moderate",
    "notes": "Northwind holds the warehouse O&M and prior reconciliation work.",
}

FIT = {
    "coverage": [
        {"requirement_id": "R1", "coverage": "covered", "capability_id": "C1",
         "reason": "Reconciliation services with audit trails are C1's core evidence."},
        {"requirement_id": "R2", "coverage": "covered", "capability_id": "C2",
         "reason": "C2 migrated batch ETL to streaming with per-record lineage."},
        {"requirement_id": "R4", "coverage": "covered", "capability_id": "C3",
         "reason": "Planted: R4 was removed in reconcile, so this label must be dropped."},
    ],
    "references": [
        {"reference_id": "P1", "relevance": "same_work", "requirement_ids": ["R1"],
         "reason": "Reconciliation engine and agent tooling."},
        {"reference_id": "P2", "relevance": "same_work", "requirement_ids": ["R2"],
         "reason": "Federal data pipeline modernization."},
        {"reference_id": "P9", "relevance": "same_work", "requirement_ids": ["R1"],
         "reason": "Planted: no such reference in the profile."},
    ],
    "gaps": ["FedRAMP High delivery experience"],
    "teaming_suggestions": ["Team with a FedRAMP High experienced prime"],
}


def narrative(bad: bool) -> dict[str, Any]:
    quote = "replace manual reconciliation with automated, auditable pipelines"
    return {
        "headline": "Bid: strong technical fit; FedRAMP High is the gap to close.",
        "scope": [{"text": "VA wants automated, auditable reconciliation.", "kind": "fact",
                   "citations": [c("pws#p3", "replace manual reconcilation with spreadsheets" if bad else quote)]}],
        "fit": [{"text": "The reconciliation work plays to our strengths.", "kind": "judgment"}],
        "competition": [{"text": "Northwind runs the current warehouse.", "kind": "fact",
                         "award_ids": ["DEMO-36C10X21F0091"]}],
        "next_steps": ["Find a FedRAMP High partner."],
        "open_questions": ["Which LLMs are approved in VA Enterprise Cloud?"],
    }


REQUIREMENTS_2 = {
    "scope_summary": "Army wants structured cabling and fiber installed in a SCIF at Redstone Arsenal.",
    "set_aside_text": "8(a) Set-Aside", "naics": "238210", "response_deadline": "2027-01-22",
    "facility_clearance_level": "top_secret",
    "facility_clearance_evidence": c("sow#p3", "The Contractor shall possess a TOP SECRET Facility Clearance (FCL)"),
    "personnel_clearance_level": "ts_sci",
    "personnel_clearance_evidence": c("sow#p3", "All personnel performing on-site work shall hold an active TS/SCI clearance."),
    "hosting_level": "not_stated", "hosting_evidence": None,
    "evaluation_basis": None,
    "requirements": [
        {"id": "R1", "category": "security", "text": "TOP SECRET facility clearance at award.",
         "citations": [c("sow#p3", "The Contractor shall possess a TOP SECRET Facility Clearance (FCL) at the time of award")]},
        {"id": "R2", "category": "technical", "text": "Install Cat 6A copper and single-mode fiber in a SCIF.",
         "citations": [c("sow#p2", "install Category 6A copper cabling, single-mode fiber backbone")]},
        {"id": "R3", "category": "personnel", "text": "Installers hold BICSI Installer 2 or higher.",
         "citations": [c("sow#p4", "all installers shall hold BICSI Installer 2 certification or higher")]},
    ],
    "ambiguities": [],
}
INTEL_2 = {"candidates": [
    {"award_id": "DEMO-W91XYZ22C0012", "label": "same_work", "reason": "SCIF cabling and fiber at Redstone Arsenal."}],
    "searches_run": [], "confidence": "high", "notes": "One prior award for the same SCIF cabling work."}
FIT_2 = {
    "coverage": [
        {"requirement_id": "R2", "coverage": "not_covered", "capability_id": None, "reason": "No cabling work."},
        {"requirement_id": "R3", "coverage": "not_covered", "capability_id": None, "reason": "No BICSI installers."},
    ],
    "references": [
        {"reference_id": "P1", "relevance": "unrelated", "requirement_ids": [], "reason": "Software, not cabling."},
        {"reference_id": "P2", "relevance": "unrelated", "requirement_ids": [], "reason": "Software, not cabling."},
    ],
    "gaps": ["No structured cabling work", "No cleared installers"], "teaming_suggestions": [],
}
NARRATIVE_2 = {
    "headline": "No bid: 8(a) set-aside and a TOP SECRET facility clearance we don't have.",
    "scope": [{"text": "A TS facility clearance is required at award.", "kind": "fact",
               "citations": [c("sow#p3", "TOP SECRET Facility Clearance (FCL) at the time of award")]}],
    "fit": [], "competition": [], "next_steps": [], "open_questions": [],
}

_BY_FIELD = {"requirements": "req", "coverage": "fit", "scope": "narrative", "decisions": "screen"}


class FakeMessages:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.writer_calls = 0

    async def create(self, **kw: Any) -> SimpleNamespace:
        self.calls.append(kw)
        assert kw.get("tool_choice", {}).get("type") not in {"tool", "any"}, "forced tool_choice not supported"
        first_msg = str(kw["messages"][0]["content"])
        second = "DEMO-0002" in first_msg or "238210" in first_msg

        if "output_config" in kw:
            assert "tools" not in kw
            props = kw["output_config"]["format"]["schema"]["properties"]
            kind = next(v for k, v in _BY_FIELD.items() if k in props)
            if kind == "req":
                return _json(REQUIREMENTS_2 if second else REQUIREMENTS)
            if kind == "fit":
                return _json(FIT_2 if second else FIT)
            if kind == "narrative":
                if second:
                    return _json(NARRATIVE_2)
                self.writer_calls += 1
                return _json(narrative(bad=self.writer_calls == 1))
            return _json({"decisions": [
                {"notice_id": "DEMO-0001", "priority": "deep_triage", "reason": "Data + AI, small business"},
                {"notice_id": "DEMO-0002", "priority": "skip", "reason": "8(a) and TS facility clearance"},
            ]})

        # intel tool loop
        if second:
            return _tool(_block("submit", INTEL_2))
        searched = any(isinstance(m["content"], list) and any(isinstance(b, dict) and b.get("type") == "tool_result"
                       for b in m["content"]) for m in kw["messages"])
        if not searched:
            return _tool(_block("search_awards", {"agency": "Department of Veterans Affairs",
                                                  "keywords": ["reconciliation"]}))
        return _tool(_block("submit", INTEL))


class FakeAnthropic:
    def __init__(self) -> None:
        self.messages = FakeMessages()


class FailingMessages(FakeMessages):
    """Same as FakeMessages, but the named steps raise like an API outage would."""

    def __init__(self, fail: set[str]) -> None:
        super().__init__()
        self.fail = fail

    async def create(self, **kw: Any) -> SimpleNamespace:
        if "output_config" in kw:
            props = kw["output_config"]["format"]["schema"]["properties"]
            step = next(v for k, v in _BY_FIELD.items() if k in props)
        else:
            step = "intel"
        if step in self.fail:
            raise RuntimeError(f"simulated outage in {step}")
        return await super().create(**kw)


class FailingAnthropic:
    def __init__(self, fail: set[str]) -> None:
        self.messages = FailingMessages(fail)
