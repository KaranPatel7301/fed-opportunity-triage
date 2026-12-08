import json
from pathlib import Path

from mcp import Client

import fake_llm
from fake_llm import FakeAnthropic
from triage import orchestrator, rules
from triage.agents.grounding import check_narrative, quote_found, strip_failed
from triage.llm import LLM, strict_schema
from triage.mcp_server import server
from triage.schemas import CompetitiveIntel, ModelScores, Narrative, RequirementsExtraction
from triage.trace import Trace


ROOT = Path(__file__).resolve().parents[1]


def fake_llm_for(trace: Trace) -> LLM:
    return LLM(trace, FakeAnthropic(), cache=False)


# ---------- MCP server ----------
async def test_mcp_tools_and_documents():
    async with Client(server) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert {"search_opportunities", "get_opportunity", "read_document", "search_awards"} <= names
        opp = json.loads((await c.call_tool("get_opportunity", {"notice_id": "DEMO-0001"})).content[0].text)
        assert opp["naicsCode"] == "541512" and opp["setAsideCode"] == "SBA"
        text = (await c.call_tool("read_document", {"notice_id": "DEMO-0001", "doc_id": "pws"})).content[0].text
        assert "[pws#p5] 3.2 Automated Reconciliation." in text


async def test_unknown_opportunity_returns_error_not_crash():
    async with Client(server) as c:
        out = json.loads((await c.call_tool("get_opportunity", {"notice_id": "NOPE"})).content[0].text)
        assert "error" in out


# ---------- rules engine (no model) ----------
def test_normalize_agency_and_set_aside():
    assert rules.toptier_agency("VETERANS AFFAIRS, DEPARTMENT OF.X.Y") == "Department of Veterans Affairs"
    assert rules.toptier_agency("DEPT OF DEFENSE.DEPT OF THE ARMY") == "Department of Defense"
    assert rules.set_aside_from_text("8(a) Set-Aside (FAR 19.8)") == "8a"
    assert rules.set_aside_from_text("Service-Disabled Veteran-Owned Small Business") == "sdvosb"


def test_reconcile_flags_metadata_mismatch():
    facts = rules.normalize({"noticeId": "X", "setAsideCode": "SBA", "naicsCode": "541512",
                             "responseDeadLine": "2027-01-08T14:00:00-05:00"})
    req = RequirementsExtraction.model_validate(fake_llm.REQUIREMENTS | {"set_aside_text": "8(a) set-aside",
                                                                         "response_deadline": "2027-01-15"})
    fields = {b.field for b in rules.reconcile(facts, req)}
    assert fields == {"set_aside", "response_deadline"}


def test_gates_fail_closed_for_mismatched_opportunity():
    facts = rules.normalize({"noticeId": "X", "setAsideCode": "8A", "naicsCode": "238210",
                             "responseDeadLine": "2099-01-01"})
    req = RequirementsExtraction.model_validate(fake_llm.REQUIREMENTS_2)
    g = {x.gate: x.status for x in rules.gates(facts, req, rules.load_profile())}
    assert g == {"eligibility": "fail", "naics": "fail", "clearance": "fail", "timeline": "pass"}


# ---------- pricing: labeled awards, code-built incumbents and price sample ----------
def _intel(*cands):
    return CompetitiveIntel.model_validate({
        "candidates": [{"award_id": a, "label": l, "reason": "r"} for a, l in cands],
        "searches_run": [], "confidence": "moderate", "notes": ""})


def _row(aid, who, amount):
    return {"Award ID": aid, "Recipient Name": who, "Award Amount": amount}


def test_adjacent_only_award_is_never_priced():
    rows = {"BIG": _row("BIG", "Megacorp", 30_000_000)}
    v, _ = rules.verify_intel(_intel(("BIG", "adjacent")), rows)
    assert v.price_sample == [] and v.comparable_median_usd is None and v.incumbents == []
    assert v.adjacent[0].name == "Megacorp"
    line = rules.scale_score(v, rules.load_profile())
    assert line.known is False and line.score == 0  # unknown, not estimated from the $30M adjacent award


def test_incumbents_grouped_by_recipient_on_the_row():
    rows = {"A1": _row("A1", "Acme Federal", 100), "A2": _row("A2", "Beta LLC", 300), "A3": _row("A3", "Acme Federal", 50)}
    v, _ = rules.verify_intel(_intel(("A1", "same_work"), ("A2", "same_work"), ("A3", "same_work")), rows)
    assert [(i.name, i.total_usd, len(i.awards)) for i in v.incumbents] == [("Beta LLC", 300, 1), ("Acme Federal", 150, 2)]
    assert sorted(p.award_id for p in v.price_sample) == ["A1", "A2", "A3"] and v.comparable_median_usd == 100


def test_repeated_and_unknown_ids_dropped():
    rows = {"A1": _row("A1", "Acme", 100)}
    v, breaks = rules.verify_intel(_intel(("A1", "same_work"), ("A1", "adjacent"), ("FAKE", "same_work")), rows)
    assert [p.award_id for p in v.price_sample] == ["A1"] and v.adjacent == []
    assert sorted(b.found for b in breaks) == ["A1", "FAKE"]


def test_same_work_award_without_amount_is_not_priced():
    rows = {"A1": _row("A1", "Acme", None), "A2": _row("A2", "Acme", "n/a"), "A3": _row("A3", "Acme", 0)}
    v, breaks = rules.verify_intel(_intel(("A1", "same_work"), ("A2", "same_work"), ("A3", "same_work")), rows)
    assert v.price_sample == [] and v.comparable_median_usd is None
    assert v.incumbents[0].name == "Acme" and len(v.incumbents[0].awards) == 3
    assert {b.field for b in breaks} == {"price_sample"}


def test_intel_outage_shows_leads_but_value_stays_unknown():
    rows = {"A1": _row("A1", "Acme", 900), "A2": _row("A2", "Beta", 100)}
    v, _ = rules.verify_intel(rules.fallback_intel(rows), rows)
    assert [l.name for l in v.leads] == ["Acme", "Beta"] and v.incumbents == [] and v.price_sample == []
    assert v.confidence == "low" and rules.scale_score(v, rules.load_profile()).known is False


async def test_search_budget_counts_actual_tool_calls():
    import fake_llm as fl

    class Greedy(fl.FakeMessages):
        async def create(self, **kw):
            if "output_config" not in kw and any(t["name"] == "search_awards" for t in kw["tools"]):
                calls = [fl._block("search_awards", {"keywords": [f"q{i}"]}) for i in range(2)]
                return fl._tool(*calls)  # two searches per turn, forever
            if "output_config" not in kw:
                return fl._tool(fl._block("submit", fl.INTEL_2))
            return await super().create(**kw)

    fake = FakeAnthropic()
    fake.messages = Greedy()
    trace = Trace("budget")
    async with orchestrator.connect(in_process=True) as client:
        await orchestrator.triage_one("DEMO-0001", client, trace, LLM(trace, fake, cache=False))
    intel_searches = [e for e in trace.events if e["agent"] == "intel" and e["kind"] == "tool_call"]
    assert len(intel_searches) == 3  # MAX_EXTRA_SEARCHES, counted per call, not per turn
    assert any(e["kind"] == "budget" for e in trace.events)


def test_buying_office_used_for_baseline():
    path = "DEPT OF DEFENSE.DEPT OF THE NAVY.NAVAL SEA SYSTEMS COMMAND"
    assert rules.toptier_agency(path) == "Department of Defense"
    assert rules.subtier_agency(path) == "Department of the Navy"
    assert rules.subtier_agency("VETERANS AFFAIRS, DEPARTMENT OF.VETERANS AFFAIRS, DEPARTMENT OF.TAC") is None


async def test_search_awards_accepts_string_and_json_string_keywords():
    async with Client(server) as c:
        for kw in ("reconciliation", '["reconciliation"]', ["reconciliation"]):
            res = await c.call_tool("search_awards", {"agency": "Department of Veterans Affairs", "keywords": kw})
            assert not res.is_error and "DEMO-36C10X22F0177" in res.content[0].text, kw


def test_screen_prefers_notices_with_attachments():
    base = {"setAsideCode": "SBA", "naicsCode": "541512"}
    summaries = [base | {"noticeId": "thin", "responseDeadLine": "2099-06-01", "attachments": 0},
                 base | {"noticeId": "full", "responseDeadLine": "2099-01-01", "attachments": 2}]
    assert rules.screen(summaries, rules.load_profile()).decisions[0].notice_id == "full"


def test_structured_output_schemas_are_strict():
    for model in (RequirementsExtraction, ModelScores, Narrative):
        s = json.dumps(strict_schema(model))
        assert "$ref" not in s and '"additionalProperties": false' in s


# ---------- grounding ----------
def test_quote_matching():
    para = "The Contractor shall migrate existing batch ETL jobs to an event-driven architecture."
    assert quote_found("migrate existing batch ETL jobs", para)
    assert quote_found("migrate existing batch  ETL jobs.", para)
    assert not quote_found("move old batch jobs to streaming", para)


def test_narrative_check_flags_and_strips():
    n = Narrative.model_validate(fake_llm.narrative(bad=True))
    n.competition[0].award_ids = ["MADE-UP-1"]
    paragraphs = {"pws#p3": "... replace manual reconciliation with automated, auditable pipelines ..."}
    report = check_narrative(n, paragraphs, known_award_ids={"DEMO-36C10X21F0091"})
    assert len({i.claim for i in report.issues}) == 2
    cleaned, removed = strip_failed(n, report)
    assert len(removed) == 2 and cleaned.fit and not cleaned.scope and not cleaned.competition


# ---------- full pipeline ----------
async def test_pipeline_catches_every_planted_mistake():
    trace = Trace("test")
    async with orchestrator.connect(in_process=True) as client:
        r = await orchestrator.triage_one("DEMO-0001", client, trace, fake_llm_for(trace))

    breaks = {(b.stage, b.field, b.resolution) for b in r.breaks}
    assert ("reconcile", "requirement R4", "removed") in breaks             # fabricated quote
    assert ("enrich", "award_id", "removed") in breaks                      # unknown award id
    assert ("score", "competitive_position", "auto_corrected") in breaks    # score out of range
    assert [x.id for x in r.requirements.requirements] == ["R1", "R2", "R3"]
    assert r.intel.incumbents[0].name == "Northwind Federal Solutions LLC (fictional)"  # record wins
    assert r.intel.incumbents[0].total_usd == 21_500_000                    # two same-work awards, summed in code
    assert [p.award_id for p in r.intel.price_sample] == ["DEMO-36C10X21F0091", "DEMO-36C10X22F0177"]
    assert r.intel.adjacent[0].name.startswith("Bluepeak")                  # adjacent: shown, never priced

    lines = {l.dimension: (l.score, l.decided_by) for l in r.decision.lines}
    assert lines["compliance_readiness"] == (6, "code") and lines["scale_and_value"] == (10, "code")
    assert lines["competitive_position"] == (10, "model")
    assert r.decision.total == 76 and r.decision.recommendation == "bid"

    assert r.narrative_grounding.ok and not r.narrative_grounding.removed_claims  # brief built from verified data
    assert r.narrative.headline.startswith("Bid (76/100)")
    stages = [e["agent"] for e in r.events if e["kind"] == "stage" and e["status"] == "done"]
    assert stages == [s for s, _ in orchestrator.STAGES]
    assert "## Decision breakdown" in orchestrator.render_markdown(r)


async def test_gate_failure_forces_no_bid():
    trace = Trace("t2")
    async with orchestrator.connect(in_process=True) as client:
        r = await orchestrator.triage_one("DEMO-0002", client, trace, fake_llm_for(trace))
    assert r.decision.recommendation == "no_bid" and r.decision.total <= 20


async def test_replay_cache_makes_reruns_identical(tmp_path):
    results = []
    for run in ("a", "b"):
        trace = Trace(run)
        llm = LLM(trace, FakeAnthropic(), cache=True, cache_dir=tmp_path)
        async with orchestrator.connect(in_process=True) as client:
            results.append((await orchestrator.triage_one("DEMO-0002", client, trace, llm), llm))
    (r1, _), (r2, llm2) = results
    assert r1.decision == r2.decision and r1.narrative == r2.narrative
    assert set(llm2.cache_hits) == {"extractor", "intel", "judge"}
    assert llm2.client.messages.calls == []  # second run made zero API calls


async def test_scan_screens_then_triages():
    trace = Trace("scan")
    async with orchestrator.connect(in_process=True) as client:
        _, results = await orchestrator.scan(client, trace, llm=fake_llm_for(trace))
    assert [r.notice_id for r in results] == ["DEMO-0001"]


async def test_stdio_transport():
    async with orchestrator.connect() as client:
        out = await client.call_tool("get_opportunity", {"notice_id": "DEMO-0001"})
        assert "DEMO-0001" in out.content[0].text


# ---------- fallbacks ----------
async def _run_with_failures(notice: str, fail: set[str]):
    from fake_llm import FailingAnthropic

    trace = Trace("fail")
    async with orchestrator.connect(in_process=True) as client:
        return await orchestrator.triage_one(notice, client, trace, LLM(trace, FailingAnthropic(fail), cache=False))


async def test_every_model_step_failing_still_produces_a_safe_brief():
    r = await _run_with_failures("DEMO-0001", {"req", "intel", "scores", "narrative"})
    assert r.degraded == ["extract", "enrich"]           # judge is skipped when extraction failed
    assert r.decision.recommendation == "needs_review"   # never a guess
    lines = {l.dimension: l for l in r.decision.lines}
    assert lines["compliance_readiness"].score == 0      # not scored when documents weren't read
    assert {g.gate: g.status for g in r.decision.gates}["clearance"] == "unknown"
    assert r.intel.leads and not r.intel.incumbents and r.intel.confidence == "low"  # unreviewed leads only
    assert r.intel.price_sample == []                       # value stays unknown after an intel outage
    assert r.narrative_grounding.ok                        # template brief is grounded by construction
    assert all(b.resolution == "needs_review" for b in r.breaks if b.field == "model_step")


async def test_gate_failure_still_wins_when_models_are_down():
    r = await _run_with_failures("DEMO-0002", {"req", "intel", "scores", "narrative"})
    assert r.decision.recommendation in {"no_bid", "needs_review"}
    gates = {g.gate: g.status for g in r.decision.gates}
    assert gates["eligibility"] == "fail" and gates["naics"] == "fail"  # metadata alone is enough
    assert r.decision.recommendation == "no_bid"


async def test_brief_is_deterministic():
    briefs = []
    for _ in range(2):
        trace = Trace("det")
        async with orchestrator.connect(in_process=True) as client:
            r = await orchestrator.triage_one("DEMO-0001", client, trace, fake_llm_for(trace))
        briefs.append(r.narrative)
    assert briefs[0] == briefs[1]  # same model outputs in -> identical brief out


def test_screen_is_code_only():
    summaries = [
        {"noticeId": "A", "setAsideCode": "SBA", "naicsCode": "541512", "responseDeadLine": "2099-01-01"},
        {"noticeId": "B", "setAsideCode": "8A", "naicsCode": "541512", "responseDeadLine": "2099-01-01"},
        {"noticeId": "C", "setAsideCode": None, "naicsCode": "238210", "responseDeadLine": "2099-01-01"},
    ]
    res = {d.notice_id: d.priority for d in rules.screen(summaries, rules.load_profile()).decisions}
    assert res == {"A": "deep_triage", "B": "skip", "C": "skip"}


def test_borderline_flag():
    from triage.schemas import GateResult, ScoreLine

    g = [GateResult(gate="eligibility", status="pass", reasoning="")]

    def lines(tech):
        return [ScoreLine(dimension=d, score=s, max_score=rules.MAX[d], decided_by="code", reasoning="")
                for d, s in (("technical_match", tech), ("past_performance", 15), ("compliance_readiness", 10),
                             ("scale_and_value", 10), ("competitive_position", 5))]

    assert rules.decide(g, lines(31)).borderline          # 71: within 3 of the 70 line
    assert not rules.decide(g, lines(25)).borderline      # 65: clear of both lines


# ---------- SAM.gov client edge cases (no network) ----------
def _live_sam(monkeypatch, tmp_path, handler):
    import httpx
    from types import SimpleNamespace

    import triage.data.sam as sam_mod

    fake_settings = SimpleNamespace(live=True, sam_api_key="KEY", cache_dir=tmp_path,
                                    fixtures_dir=tmp_path / "fixtures")
    monkeypatch.setattr(sam_mod, "settings", fake_settings)
    seen = []

    def fake_get(url, **kw):
        seen.append(str(url))
        return handler(httpx.URL(url), httpx.Request("GET", url))

    monkeypatch.setattr(sam_mod.httpx, "get", fake_get)
    return sam_mod.SamClient(), seen


def test_api_key_is_added_without_dropping_existing_query(monkeypatch, tmp_path):
    import httpx

    client, seen = _live_sam(monkeypatch, tmp_path,
                             lambda u, req: httpx.Response(200, json={"description": "<p>Hello</p>"}, request=req))
    client._get("https://api.sam.gov/prod/opportunities/v1/noticedesc?noticeid=ABC")
    assert "noticeid=ABC" in seen[0] and "api_key=KEY" in seen[0]


def test_failed_description_is_skipped_not_fatal(monkeypatch, tmp_path):
    import httpx

    client, _ = _live_sam(monkeypatch, tmp_path, lambda u, req: httpx.Response(400, request=req))
    opp = {"noticeId": "N1", "title": "t", "description": "https://api.sam.gov/x?noticeid=N1", "resourceLinks": []}
    client._remember(opp)
    docs, problems = client.get_documents("N1")
    assert docs == [] and problems and problems[0].startswith("description: HTTPStatusError")


async def test_zero_requirements_means_needs_review_not_a_guess():
    import fake_llm as fl

    class Thin(fl.FakeMessages):
        async def create(self, **kw):
            if "output_config" in kw and "requirements" in kw["output_config"]["format"]["schema"]["properties"]:
                return fl._json(fl.REQUIREMENTS | {"requirements": []})
            return await super().create(**kw)

    fake = FakeAnthropic()
    fake.messages = Thin()
    trace = Trace("thin")
    async with orchestrator.connect(in_process=True) as client:
        r = await orchestrator.triage_one("DEMO-0001", client, trace, LLM(trace, fake, cache=False))
    assert r.model_scores is None and r.decision.recommendation == "needs_review"
    assert any(b.field == "requirements" for b in r.breaks)


async def test_saved_list_needs_no_sam_request_and_includes_fixtures():
    async with Client(server) as c:
        rows = [json.loads(b.text) for b in (await c.call_tool("list_saved_opportunities", {})).content]
    ids = {r["noticeId"] for r in rows}
    assert {"DEMO-0001", "DEMO-0002"} <= ids and all(r["fixture"] for r in rows if r["noticeId"].startswith("DEMO"))


def test_no_set_aside_spellings_mean_full_and_open():
    for code, desc in (("NONE", "No Set aside used"), (None, "No Set aside used"), ("", None)):
        f = rules.normalize({"noticeId": "X", "setAsideCode": code, "setAside": desc})
        assert f.set_aside_code is None and f.set_aside_category is None
    g = rules.gates(rules.normalize({"noticeId": "X", "setAsideCode": "NONE", "setAside": "No Set aside used"}),
                    RequirementsExtraction.model_validate(fake_llm.REQUIREMENTS), rules.load_profile())
    assert g[0].status == "pass"


# ---------- fixture vs real: source identification and public links ----------
import pytest  # noqa: E402

REAL_URL = "https://sam.gov/opp/REALWITHURL00000000000000000001/view"


@pytest.fixture
def cached_records():
    """Cached real records (one with a SAM.gov URL, one without) plus an old cached copy of a
    fixture that still carries the fake URL bundled fixtures used to have."""
    from triage.config import settings

    folder = settings.cache_dir / "sam" / "opportunities"
    folder.mkdir(parents=True, exist_ok=True)
    base = json.loads((settings.fixtures_dir / "opportunities" / "DEMO-0001.json").read_text())
    records = {
        "REALWITHURL00000000000000000001": base | {"noticeId": "REALWITHURL00000000000000000001",
                                                   "title": "Zeta Records Modernization", "uiLink": REAL_URL},
        "REALNOURL0000000000000000000001": {k: v for k, v in base.items() if k != "uiLink"}
        | {"noticeId": "REALNOURL0000000000000000000001", "title": "Zeta Linkless Notice"},
        "DEMO-0001": base | {"uiLink": "https://sam.gov/opp/DEMO-0001/view"},  # old cached fixture payload
    }
    paths = []
    for nid, rec in records.items():
        p = folder / f"{nid}.json"
        p.write_text(json.dumps(rec))
        paths.append(p)
    yield records
    for p in paths:
        p.unlink()


def _by_id(rows):
    return {r["noticeId"]: r for r in rows}


def test_saved_list_flags_fixtures_and_keeps_real_links(cached_records):
    from triage.data.sam import SamClient

    rows = _by_id(SamClient().saved())
    assert rows["DEMO-0001"]["fixture"] is True and rows["DEMO-0001"]["uiLink"] is None  # old fake URL dropped
    assert rows["DEMO-0002"]["fixture"] is True and rows["DEMO-0002"]["uiLink"] is None
    assert rows["REALWITHURL00000000000000000001"]["uiLink"] == REAL_URL
    assert rows["REALWITHURL00000000000000000001"]["fixture"] is False
    assert rows["REALNOURL0000000000000000000001"]["uiLink"] is None
    assert rows["REALNOURL0000000000000000000001"]["fixture"] is False


def test_offline_keyword_search_flags_fixtures(cached_records):
    from triage.data.sam import SamClient

    sam = SamClient()
    fixture_hit = _by_id(sam.search(keywords="Classified Network Infrastructure Upgrade and Facility Cabling"))
    assert fixture_hit["DEMO-0002"]["fixture"] is True and fixture_hit["DEMO-0002"]["uiLink"] is None
    real_hit = _by_id(sam.search(keywords="Zeta"))
    assert real_hit["REALWITHURL00000000000000000001"]["uiLink"] == REAL_URL
    assert real_hit["REALNOURL0000000000000000000001"]["uiLink"] is None
    assert not any(r["fixture"] for r in real_hit.values())


async def test_mcp_detail_flags_fixtures_and_keeps_real_links(cached_records):
    async with Client(server) as c:
        async def detail(nid):
            return json.loads((await c.call_tool("get_opportunity", {"notice_id": nid})).content[0].text)

        demo = await detail("DEMO-0001")
        assert demo["fixture"] is True and demo["uiLink"] is None
        real = await detail("REALWITHURL00000000000000000001")
        assert real["fixture"] is False and real["uiLink"] == REAL_URL
        bare = await detail("REALNOURL0000000000000000000001")
        assert bare["fixture"] is False and bare["uiLink"] is None


def test_bundled_fixtures_carry_no_public_url():
    from triage.config import settings

    for p in (settings.fixtures_dir / "opportunities").glob("*.json"):
        assert "uiLink" not in json.loads(p.read_text()), p.name


def test_list_marks_screened_out_notices_and_counts_fixture_attachments():
    from fastapi.testclient import TestClient

    from triage.web import app

    rows = {r["noticeId"]: r for r in TestClient(app).get("/api/opportunities").json()}
    assert rows["DEMO-0001"]["screen"]["pass"] is True
    assert rows["DEMO-0002"]["screen"]["pass"] is False and "8a" in rows["DEMO-0002"]["screen"]["reason"]
    assert rows["DEMO-0001"]["attachments"] == 1  # the bundled PWS, not the empty resourceLinks


async def test_detail_counts_loaded_attachments():
    async with Client(server) as c:
        opp = json.loads((await c.call_tool("get_opportunity", {"notice_id": "DEMO-0001"})).content[0].text)
    assert opp["attachments"] == 1


# ---------- evidence: gate fields bound to exact clauses ----------
def test_quote_match_is_exact_on_numbers_and_negation():
    para = "The Contractor shall deliver the transition plan within 90 days of award. A clearance is not required."
    assert quote_found("within 90 days of award", para)
    assert quote_found("deliver the transition plan within 90 days", para.replace(" ", "  "))  # whitespace only
    assert not quote_found("within 30 days of award", para)    # 30/90 mismatch
    assert not quote_found("90 days", "within 190 days")         # numbers match on whole words
    assert not quote_found("a clearance is required", para)     # negation preserved
    assert not quote_found("A clearance is ... required", para)  # ellipsis may not skip a negation


def test_requirement_with_wrong_number_is_dropped():
    paragraphs = {"pws#p3": "Deliver the transition plan within 90 days of award."}
    req = RequirementsExtraction.model_validate(fake_llm.REQUIREMENTS | {"requirements": [
        {"id": "R1", "category": "schedule", "text": "Transition plan within 30 days.",
         "citations": [{"paragraph_id": "pws#p3", "quote": "within 30 days of award"}]}]})
    from triage.agents.grounding import check_extraction

    kept, _, breaks = check_extraction(req, paragraphs)
    assert kept.requirements == [] and ("reconcile", "requirement R1") in {(b.stage, b.field) for b in breaks}


async def test_unsupported_clearance_becomes_unknown_but_valid_requirements_stay(monkeypatch):
    # The clause is real (Tier 2), but it does not say Secret. Technical requirements are fine.
    monkeypatch.setattr(fake_llm, "REQUIREMENTS", fake_llm.REQUIREMENTS | {
        "personnel_clearance_level": "secret",
        "personnel_clearance_evidence": fake_llm.c("pws#p8", "favorably adjudicated Tier 2 (Moderate Risk) background investigation"),
    })
    trace = Trace("evidence")
    async with orchestrator.connect(in_process=True) as client:
        r = await orchestrator.triage_one("DEMO-0001", client, trace, fake_llm_for(trace))
    assert r.requirements.personnel_clearance_level == "not_stated"          # downgraded, not trusted
    assert any(b.field == "personnel_clearance_level" and b.resolution == "removed" for b in r.breaks)
    assert [x.id for x in r.requirements.requirements] == ["R1", "R2", "R3"]  # valid requirements kept
    gate = {g.gate: g for g in r.decision.gates}["clearance"]
    assert gate.status == "unknown"                                           # facility rule can't apply either
    assert r.decision.recommendation == "needs_review"                        # unresolved gate, bid still possible
    assert r.decision.open_items and "clearance" in r.decision.open_items[0]


def test_gate_clauses_carry_through_to_gates():
    req = RequirementsExtraction.model_validate(fake_llm.REQUIREMENTS)
    from triage.agents.grounding import check_extraction

    paragraphs = {"pws#p8": open(ROOT / "fixtures/attachments/DEMO-0001/PWS.txt").read().split("\n\n")[7],
                  "pws#p4": "x", "pws#p5": "detect, classify, and route record-level mismatches",
                  "pws#p3": "y"}
    req, _, breaks = check_extraction(req, paragraphs)
    assert not [b for b in breaks if b.field.endswith("_level")]
    facts = rules.normalize(json.load(open(ROOT / "fixtures/opportunities/DEMO-0001.json")))
    clr = {g.gate: g for g in rules.gates(facts, req, rules.load_profile())}["clearance"]
    assert clr.status == "pass" and {c.paragraph_id for c in clr.citations} == {"pws#p8"}
    line = rules.compliance_score(req, rules.load_profile())
    assert line.known and line.citations[0].quote.endswith("FedRAMP High")


def test_unstated_hosting_is_unknown_and_unstated_facility_follows_personnel():
    base = RequirementsExtraction.model_validate(fake_llm.REQUIREMENTS)
    profile = rules.load_profile()
    line = rules.compliance_score(base.model_copy(update={"hosting_level": "not_stated", "hosting_evidence": None}), profile)
    assert line.known is False and line.score == 0
    facts = rules.normalize(json.load(open(ROOT / "fixtures/opportunities/DEMO-0001.json")))
    unstated_f = base.model_copy(update={"facility_clearance_level": "not_stated", "facility_clearance_evidence": None})
    assert {g.gate: g.status for g in rules.gates(facts, unstated_f, profile)}["clearance"] == "pass"
    both = unstated_f.model_copy(update={"personnel_clearance_level": "not_stated", "personnel_clearance_evidence": None})
    assert {g.gate: g.status for g in rules.gates(facts, both, profile)}["clearance"] == "unknown"


def test_gate_policy_failed_forces_no_bid_unresolved_forces_review():
    from triage.schemas import GateResult, ScoreLine

    def lines(known=True):
        return [ScoreLine(dimension=d, score=s, max_score=rules.MAX[d], decided_by="code", reasoning="",
                          known=known or d != "scale_and_value")
                for d, s in (("technical_match", 36), ("past_performance", 14), ("compliance_readiness", 15),
                             ("scale_and_value", 10), ("competitive_position", 10))]

    ok = GateResult(gate="eligibility", status="pass", reasoning="")
    unknown = GateResult(gate="clearance", status="unknown", reasoning="not stated")
    failed = GateResult(gate="naics", status="fail", reasoning="not registered")
    assert rules.decide([ok], lines()).recommendation == "bid"
    assert rules.decide([ok, unknown], lines()).recommendation == "needs_review"
    d = rules.decide([ok, unknown, failed], lines(known=False))
    assert d.recommendation == "no_bid" and d.total == d.total_max == 20 and d.capped
    low = [l.model_copy(update={"score": 0}) for l in lines()]
    assert rules.decide([ok, unknown], low).recommendation == "no_bid"  # can't reach a bid even if resolved


async def test_clause_late_in_a_long_document_is_read(monkeypatch):
    from triage import mcp_server
    from triage.data.documents import to_document
    from triage.llm import McpTools

    body = "\n\n".join(f"Paragraph {i}: routine contract language for section {i}." for i in range(1, 500))
    doc = to_document("pws", "PWS", body + "\n\nContractor personnel shall hold an active SECRET clearance.")
    monkeypatch.setitem(mcp_server._FETCHED, "LONG-1", ({"pws": doc}, ()))
    trace = Trace("long")
    async with orchestrator.connect(in_process=True) as client:
        tools = McpTools(client, trace)
        await tools.load()
        pages, breaks = await orchestrator.read_documents(tools, "LONG-1", [{"doc_id": "pws", "paragraphs": 500}])
        assert len(pages) == 4 and not breaks                      # 150 per page, all four read
        assert "[pws#p500] Contractor personnel shall hold an active SECRET clearance." in "\n".join(pages)

        pages, breaks = await orchestrator.read_documents(tools, "LONG-1", [{"doc_id": "pws", "paragraphs": 500}],
                                                          budget=5_000)
        assert breaks and breaks[0].field == "document coverage" and "of 500" in breaks[0].found
        assert "were not read" in pages[-1]                         # the extractor is told, too


def test_partial_attachment_download_is_retried_and_reported(tmp_path):
    from triage.data.sam import SamClient

    calls: list[str] = []
    outage = {"b"}

    def get(link):
        calls.append(link)
        if link in outage:
            raise ConnectionError("timeout")
        return type("R", (), {"headers": {"content-disposition": f'attachment; filename="{link}.txt"'},
                              "content": b"text"})()

    sam = SamClient.__new__(SamClient)
    sam._get = get
    problems = sam._download_attachments(["a", "b", "c"], tmp_path, max_files=4)
    assert calls == ["a", "b", "c"] and len(problems) == 1 and "will retry" in problems[0]

    calls.clear()
    problems = sam._download_attachments(["a", "b", "c"], tmp_path, max_files=4)
    assert calls == ["b"] and len(problems) == 1                 # only the failure is retried, still reported

    outage.clear()
    calls.clear()
    assert sam._download_attachments(["a", "b", "c"], tmp_path, max_files=4) == [] and calls == ["b"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["_manifest.json", "a.txt", "b.txt", "c.txt"]
