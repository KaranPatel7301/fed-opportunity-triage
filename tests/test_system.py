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


def test_intel_outage_keeps_every_award_unclassified():
    rows = {"A1": _row("A1", "Acme", 900), "A2": _row("A2", "Beta", 100)}
    v, breaks = rules.verify_intel(rules.fallback_intel(rows), rows)
    assert [u.name for u in v.unclassified] == ["Acme", "Beta"] and v.incumbents == [] and v.price_sample == []
    assert v.confidence == "low" and rules.scale_score(v, rules.load_profile()).known is False
    line = rules.competitive_line(v.model_copy(update={"searches_ok": 1}))
    assert (line.known, line.score, line.upper) == (False, 3, 10)   # two possible competitors: 3 to 10
    assert any(b.field == "award labels" and b.resolution == "needs_review" for b in breaks)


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
    assert ("score", "coverage", "removed") in breaks                      # label for a removed requirement
    assert ("score", "references", "removed") in breaks                    # reference id not in the profile
    assert [x.id for x in r.requirements.requirements] == ["R1", "R2", "R3"]
    assert r.intel.incumbents[0].name == "Northwind Federal Solutions LLC (fictional)"  # record wins
    assert r.intel.incumbents[0].total_usd == 21_500_000                    # two same-work awards, summed in code
    assert [p.award_id for p in r.intel.price_sample] == ["DEMO-36C10X21F0091", "DEMO-36C10X22F0177"]
    assert r.intel.adjacent[0].name.startswith("Bluepeak")                  # adjacent: shown, never priced

    lines = {l.dimension: (l.score, l.decided_by) for l in r.decision.lines}
    assert lines["technical_match"] == (40, "model_labels")       # R1, R2 covered of 2
    assert lines["past_performance"] == (17, "model_labels")      # P2 sub same work 15 + 0.25 x P1 8.75
    assert lines["compliance_readiness"] == (6, "code") and lines["scale_and_value"] == (10, "code")
    assert lines["competitive_position"] == (5, "model_labels")   # one same-work incumbent
    assert r.decision.total == r.decision.total_max == 78 and r.decision.recommendation == "bid"

    assert r.narrative_grounding.ok and not r.narrative_grounding.removed_claims  # brief built from verified data
    assert r.narrative.headline.startswith("Bid (78/100)")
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
    r = await _run_with_failures("DEMO-0001", {"req", "intel", "fit"})
    assert r.degraded == ["extract", "enrich"]           # judge is skipped when extraction failed
    assert r.decision.recommendation == "needs_review"   # never a guess
    lines = {l.dimension: l for l in r.decision.lines}
    assert lines["compliance_readiness"].score == 0      # not scored when documents weren't read
    assert {g.gate: g.status for g in r.decision.gates}["clearance"] == "unknown"
    assert r.intel.unclassified and not r.intel.incumbents and r.intel.confidence == "low"  # nothing classified
    assert r.intel.price_sample == []                       # value stays unknown after an intel outage
    assert r.narrative_grounding.ok                        # template brief is grounded by construction
    assert all(b.resolution == "needs_review" for b in r.breaks if b.field == "model_step")


async def test_gate_failure_still_wins_when_models_are_down():
    r = await _run_with_failures("DEMO-0002", {"req", "intel", "fit"})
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
    assert docs == [] and problems == ["description: SourceUnavailable: SAM.gov returned HTTP 400"]  # no URL, no key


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


# ---------- fit: labels in, points out (boundary examples) ----------
from datetime import date  # noqa: E402

from triage.schemas import FitAssessment, ScoreLine  # noqa: E402


def _req(n_tech: int) -> RequirementsExtraction:
    reqs = [{"id": f"R{i}", "category": "technical", "text": f"t{i}",
             "citations": [{"paragraph_id": "pws#p1", "quote": "x"}]} for i in range(1, n_tech + 1)]
    return RequirementsExtraction.model_validate(fake_llm.REQUIREMENTS | {"requirements": reqs})


def _fit(labels, refs=()):
    return FitAssessment.model_validate({
        "coverage": [{"requirement_id": r, "coverage": c, "capability_id": cap, "reason": ""} for r, c, cap in labels],
        "references": [{"reference_id": p, "relevance": rel, "reason": ""} for p, rel in refs], "gaps": []})


def test_technical_points_formula_and_rounding():
    profile = rules.load_profile()
    req = _req(3)
    fit, _ = rules.check_fit(_fit([("R1", "covered", "C1"), ("R2", "covered", "C2"), ("R3", "partial", "C3")]),
                             req, profile)
    assert rules.technical_line(fit, req).score == 33              # 40 x 2.5 / 3 = 33.3
    req16 = _req(16)
    fit16, _ = rules.check_fit(_fit([(f"R{i}", "covered", "C1") for i in range(1, 14)]), req16, profile)
    assert rules.technical_line(fit16, req16).score == 33          # 40 x 13 / 16 = 32.5 rounds half up
    assert round(32.5) == 32                                       # (why half_up exists)


def test_fit_labels_are_checked_against_requirements_and_profile():
    profile = rules.load_profile()
    req = _req(2)
    fit, breaks = rules.check_fit(_fit([("R1", "covered", "C99"), ("R1", "covered", "C1"), ("R7", "covered", "C1")],
                                       [("P1", "same_work"), ("P1", "related"), ("P9", "same_work")]), req, profile)
    assert [(c.requirement_id, c.coverage) for c in fit.coverage] == [("R1", "not_covered"), ("R2", "not_covered")]
    assert {(b.field, b.resolution) for b in breaks} == {("coverage", "auto_corrected"), ("coverage", "removed"),
                                                          ("references", "removed")}
    assert [(x.reference_id, x.relevance) for x in fit.references] == [("P1", "same_work"), ("P2", "unrelated")]
    assert rules.technical_line(fit, req).score == 0               # an invented capability earns nothing


def test_past_performance_weights_window_and_cap():
    profile = {"past_performance": [
        {"id": "P1", "role": "federal_prime", "years": "2021-2023"},
        {"id": "P2", "role": "federal_prime", "years": "2020-2022"},
        {"id": "P3", "role": "commercial", "years": "2024-2026"}]}
    three = {"pws#p12": "Relevant past performance within the last three years will be evaluated."}
    today = date(2026, 12, 8)
    fit = _fit([], [("P1", "same_work"), ("P2", "same_work"), ("P3", "same_work")])
    line = rules.past_performance_line(fit, profile, three, today)
    assert line.score == 25 and line.citations[0].paragraph_id == "pws#p12"  # P1 ended 2023: inside 3 years
    # 2027: P1 and P2 fall outside three years; P3 commercial same work = 25 x 0.35 = 8.75 -> 9
    assert rules.past_performance_line(fit, profile, three, date(2027, 1, 2)).score == 9
    # default window is 5 years when the documents don't name one
    assert rules.past_performance_line(fit, profile, {}, date(2027, 1, 2)).score == 25
    related = _fit([], [("P1", "related"), ("P3", "unrelated")])
    assert rules.past_performance_line(related, profile, three, today).score == 13  # 25 x 1.0 x 0.5 = 12.5


def _intel_groups(n_same, n_adj, n_unclassified=0, seen=None, ok=1, failed=0):
    from triage.schemas import VerifiedIncumbent, VerifiedIntel

    inc = lambda i, l: VerifiedIncumbent(name=f"{l}{i}", awards=[], total_usd=0, relevance="", label=l)  # noqa: E731
    total = n_same + n_adj + n_unclassified
    return VerifiedIntel(incumbents=[inc(i, "same_work") for i in range(n_same)],
                         adjacent=[inc(i, "adjacent") for i in range(n_adj)],
                         unclassified=[inc(i, "unknown") for i in range(n_unclassified)],
                         comparable_low_usd=None, comparable_median_usd=None, comparable_high_usd=None,
                         awards_seen=total if seen is None else seen, searches_ok=ok, searches_failed=failed,
                         confidence="moderate", notes="")


def test_competitive_points_from_award_labels():
    pts = [rules.competitive_line(_intel_groups(s, a)).score for s, a in ((0, 0), (0, 2), (1, 0), (1, 3), (2, 0))]
    assert pts == [10, 7, 5, 5, 3]
    assert rules.competitive_line(_intel_groups(0, 0, ok=0, failed=1)).known is False   # failed source
    line = rules.competitive_line(_intel_groups(1, 0, n_unclassified=2))                  # 1 known + 2 maybe
    assert (line.known, line.score, line.upper) == (False, 3, 5)


def test_band_thresholds_and_unknown_bounds():
    from triage.schemas import GateResult

    g = [GateResult(gate="eligibility", status="pass", reasoning="")]

    def lines(tech, past=15, past_known=True):  # everything but technical adds up to 30 + past
        return [ScoreLine(dimension=d, score=s, max_score=rules.MAX[d], decided_by="code", reasoning="",
                          known=past_known or d != "past_performance")
                for d, s in (("technical_match", tech), ("past_performance", past), ("compliance_readiness", 15),
                             ("scale_and_value", 10), ("competitive_position", 5))]

    assert rules.decide(g, lines(24)).recommendation == "bid_with_teaming"   # 69
    assert rules.decide(g, lines(25)).recommendation == "bid"                # 70
    assert rules.decide(g, lines(4)).recommendation == "no_bid"              # 49
    assert rules.decide(g, lines(5)).recommendation == "bid_with_teaming"    # 50
    d = rules.decide(g, lines(40, past=0, past_known=False))                # 70 to 95: bid either way
    assert (d.total, d.total_max, d.recommendation) == (70, 95, "bid")
    d = rules.decide(g, lines(30, past=0, past_known=False))                # 60 to 85: could be either band
    assert (d.total, d.total_max, d.recommendation) == (60, 85, "needs_review")


def test_recency_window_read_from_documents():
    years, cite = rules.recency_window({"pws#p12": (ROOT / "fixtures/attachments/DEMO-0001/PWS.txt").read_text()
                                        .split("\n\n")[-1]})
    assert years == 3 and cite.quote == "last three years"
    assert rules.recency_window({"x#p1": "Nothing about references."}) == (5, None)


# ---------- saved results: versioned, legacy still readable ----------
def test_legacy_result_loads_and_is_marked(tmp_path):
    legacy = orchestrator.load_run(ROOT / "tests/data/legacy_run_0f710c6.json")  # saved by commit 0f710c6
    assert legacy.schema_version == 1 and legacy.legacy
    assert legacy.decision.total == 76 and legacy.model_scores is not None and legacy.fit is None
    assert legacy.requirements.hosting_evidence is None and legacy.intel.price_sample == []
    md = orchestrator.render_markdown(legacy)
    assert md.startswith("> Legacy result (schema 1)") and "76/100" in md


async def test_new_result_round_trips(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr(orchestrator, "settings", replace(orchestrator.settings, runs_dir=tmp_path))
    trace = Trace("rt")
    async with orchestrator.connect(in_process=True) as client:
        r = await orchestrator.triage_one("DEMO-0001", client, trace, fake_llm_for(trace), as_of=date(2026, 12, 8))
    back = orchestrator.load_run(orchestrator.save(r))
    assert back.schema_version == orchestrator.SCHEMA_VERSION and not back.legacy
    assert back.decision == r.decision and back.fit == r.fit
    assert not orchestrator.render_markdown(back).startswith("> Legacy")


# ---------- runs: unique ids, own traces and usage, evidence that resolves ----------
def test_run_ids_are_unique_and_parseable():
    ids = {orchestrator.new_run_id() for _ in range(500)}
    assert len(ids) == 500                                          # same second, still unique
    m = orchestrator.RUN_FILE.match(f"DEMO-0001-{next(iter(ids))}.json")
    assert m and m["notice"] == "DEMO-0001"
    assert orchestrator.RUN_FILE.match("DEMO-0001-20261207-101500.json")["notice"] == "DEMO-0001"  # older names
    assert orchestrator.RUN_FILE.match("DEMO-0001-20261207-101500-849ce2.json")["notice"] == "DEMO-0001"


async def test_concurrent_scan_runs_keep_their_own_trace_and_usage(monkeypatch):
    from triage.schemas import ScreenDecision, ScreenResult

    monkeypatch.setattr(rules, "screen", lambda found, profile, today=None: ScreenResult(decisions=[
        ScreenDecision(notice_id=n, priority="deep_triage", reason="") for n in ("DEMO-0001", "DEMO-0002")]))
    trace = Trace("scan")
    async with orchestrator.connect(in_process=True) as client:
        _, results = await orchestrator.scan(client, trace, llm=fake_llm_for(trace), concurrency=2)
    assert sorted(r.notice_id for r in results) == ["DEMO-0001", "DEMO-0002"]
    assert len({r.run_id for r in results}) == 2 and trace.run_id not in {r.run_id for r in results}
    for r in results:
        opened = {e["args"]["notice_id"] for e in r.events if e.get("tool") == "get_opportunity" and "args" in e}
        assert opened == {r.notice_id}                              # no events from the other notice
        calls = sum(u["calls"] for u in r.cost["per_model"].values())
        # its own calls only: extract, intel turns, judge (a shared trace would show 7 for both)
        assert calls == {"DEMO-0001": 4, "DEMO-0002": 3}[r.notice_id]
    starts = {e["notice_id"]: e["run_id"] for e in trace.events if e["kind"] == "start"}
    assert starts == {r.notice_id: r.run_id for r in results}       # the parent trace maps notice -> run


async def test_every_evidence_id_on_a_score_resolves():
    trace = Trace("ev")
    async with orchestrator.connect(in_process=True) as client:
        r = await orchestrator.triage_one("DEMO-0001", client, trace, fake_llm_for(trace), as_of=date(2026, 12, 8))
    req_ids = {x.id for x in r.requirements.requirements}
    for line in r.decision.lines:
        assert set(line.requirement_ids) <= req_ids, line.dimension
        assert set(line.award_ids) <= set(r.award_ids_seen), line.dimension
        assert set(line.profile_ids) <= set(r.profile_refs), line.dimension
        assert all(c.paragraph_id in r.sources for c in line.citations), line.dimension
    lines = {l.dimension: l for l in r.decision.lines}
    assert lines["technical_match"].profile_ids == ["C1", "C2"]
    assert lines["competitive_position"].award_ids == ["DEMO-36C10X21F0091", "DEMO-36C10X22F0177",
                                                        "DEMO-36C10X24F0310"]  # incumbent and adjacent awards
    assert lines["compliance_readiness"].citations[0].paragraph_id == "pws#p8"
    g = r.narrative_grounding
    assert g.facts == g.facts_supported > 0 and g.judgments > 0      # facts and judgments counted apart
    md = orchestrator.render_markdown(r)
    assert "## Fit labels" in md and "| R1: " in md and "C1 High-volume data reconciliation" in md
    assert '[pws#p8] "All systems shall operate' in md and f"Run {r.run_id}" in md


async def _run_with_award_search(monkeypatch, behavior):
    from triage import mcp_server

    monkeypatch.setattr(mcp_server.spending, "search_awards", behavior)
    trace = Trace("awards")
    async with orchestrator.connect(in_process=True) as client:
        return await orchestrator.triage_one("DEMO-0001", client, trace, fake_llm_for(trace), as_of=date(2026, 12, 8))


async def test_empty_award_search_is_an_answer(monkeypatch):
    r = await _run_with_award_search(monkeypatch, lambda *a, **k: [])
    lines = {l.dimension: l for l in r.decision.lines}
    assert lines["competitive_position"].known and lines["competitive_position"].score == 10
    assert lines["scale_and_value"].known is False                  # no same-work amounts: value unknown
    assert not any(b.field == "baseline_search" for b in r.breaks)
    assert any("no matching awards" in c.text for c in r.narrative.competition)
    assert (r.decision.total, r.decision.total_max, r.decision.recommendation) == (73, 83, "bid")


async def test_failed_award_source_is_unknown_not_empty(monkeypatch):
    def down(*a, **k):
        raise ConnectionError("USAspending timed out")

    r = await _run_with_award_search(monkeypatch, down)
    lines = {l.dimension: l for l in r.decision.lines}
    assert lines["competitive_position"].known is False             # a failure says nothing about competition
    assert lines["scale_and_value"].known is False
    assert r.intel.searches_failed and not r.intel.searches_ok
    assert any(b.field == "baseline_search" and b.resolution == "needs_review" for b in r.breaks)
    assert any("Award search failed" in c.text for c in r.narrative.competition)
    assert (r.decision.total, r.decision.total_max, r.decision.recommendation) == (63, 83, "needs_review")


# ---------- regression: evidence judged on the whole source clause, not the excerpt ----------
def _bind(field, level, para, quote):
    from triage.agents.grounding import check_extraction

    ev = {"facility_clearance_level": "facility_clearance_evidence",
          "personnel_clearance_level": "personnel_clearance_evidence", "hosting_level": "hosting_evidence"}[field]
    req = RequirementsExtraction.model_validate(
        fake_llm.REQUIREMENTS | {field: level, ev: {"paragraph_id": "x#p1", "quote": quote}})
    out, _, breaks = check_extraction(req, {"x#p1": para, "pws#p3": "-", "pws#p4": "-", "pws#p5": "-", "pws#p8": "-"})
    return getattr(out, field), [b for b in breaks if b.field == field]


def test_personnel_sentence_cannot_support_a_facility_clearance():
    para = "All personnel must hold Secret clearance."
    assert quote_found(para, para)                                  # the quote is real...
    level, breaks = _bind("facility_clearance_level", "secret", para, para)
    assert level == "not_stated" and breaks[0].resolution == "removed"   # ...but it is about personnel
    assert "different subject" in breaks[0].note
    assert _bind("personnel_clearance_level", "secret", para, para) == ("secret", [])  # right subject: kept


def test_excerpt_cannot_drop_the_negation_around_it():
    para = "FedRAMP High is not required."
    assert quote_found("FedRAMP High", para)                         # the excerpt is in the paragraph...
    level, breaks = _bind("hosting_level", "fedramp_high", para, "FedRAMP High")
    assert level == "not_stated" and "negates" in breaks[0].note      # ...but its clause says not required
    profile = rules.load_profile()
    req = RequirementsExtraction.model_validate(fake_llm.REQUIREMENTS | {"hosting_level": level, "hosting_evidence": None})
    assert rules.compliance_score(req, profile).known is False       # unknown, not scored as FedRAMP High


def test_hedged_conflicting_or_subjectless_clauses_go_to_review():
    cases = [
        ("hosting_level", "fedramp_high", "Systems may need FedRAMP High authorization.", "FedRAMP High"),
        ("hosting_level", "fedramp_high",
         "Production systems shall operate at FedRAMP High. FedRAMP High is not required for the pilot.", "FedRAMP High"),
        ("personnel_clearance_level", "secret", "A Secret clearance is required.", "Secret clearance is required"),
        ("facility_clearance_level", "none", "No Top Secret facility clearance is required.",
         "No Top Secret facility clearance is required."),
    ]
    for field, level, para, quote in cases:
        got, breaks = _bind(field, level, para, quote)
        assert got == "not_stated" and breaks[0].resolution == "needs_review", (para, breaks)


def test_clause_check_keeps_real_fixture_clauses():
    from triage.agents.grounding import clause_support

    pws8 = (ROOT / "fixtures/attachments/DEMO-0001/PWS.txt").read_text().split("\n\n")[7]
    sow3 = (ROOT / "fixtures/attachments/DEMO-0002/SOW.txt").read_text().split("\n\n")[2]
    assert clause_support("facility_clearance_level", "none", "No facility clearance is required.", pws8) == "supported"
    assert clause_support("personnel_clearance_level", "public_trust", "Tier 2 (Moderate Risk) background investigation",
                          pws8) == "supported"
    assert clause_support("hosting_level", "fedramp_high", "FedRAMP High", pws8) == "supported"  # clause is positive
    assert clause_support("facility_clearance_level", "top_secret", "TOP SECRET Facility Clearance (FCL)",
                          sow3) == "supported"
    assert clause_support("personnel_clearance_level", "top_secret", "TOP SECRET", sow3) == "wrong_subject"
    assert clause_support("personnel_clearance_level", "none", "No facility clearance is required.",
                          pws8) == "wrong_subject"


# ---------- regression: a retrieved award Claude didn't classify is not "no competition" ----------
def test_single_award_omitted_or_unknown_is_not_a_perfect_competition_score():
    rows = {"A1": _row("A1", "Acme Federal", 5_000_000)}
    for cands in ([], [("A1", "unknown")]):                       # Claude omits it, or labels it unknown
        v, breaks = rules.verify_intel(_intel(*cands), rows)
        v = v.model_copy(update={"searches_ok": 1})
        assert [a.award_id for u in v.unclassified for a in u.awards] == ["A1"]   # kept visible
        assert v.unclassified[0].awards[0].omitted is (not cands)
        line = rules.competitive_line(v)
        assert (line.known, line.score, line.upper) == (False, 5, 10), cands      # 5 to 10, not a known 10
        assert "A1" in line.award_ids and "could be competitors" in line.reasoning
        assert rules.scale_score(v, rules.load_profile()).known is False          # value unknown
        assert bool(breaks) is (not cands)                                         # omission is logged


def test_empty_search_is_distinct_from_unclassified_awards():
    empty = rules.competitive_line(_intel_groups(0, 0, seen=0))
    assert (empty.known, empty.score) == (True, 10) and "no awards" in empty.reasoning
    unrelated_only = rules.competitive_line(_intel_groups(0, 0, seen=4))            # 4 rows, all unrelated
    assert (unrelated_only.known, unrelated_only.score) == (True, 10) and "among those classified" in unrelated_only.reasoning
    unclassified = rules.competitive_line(_intel_groups(0, 0, n_unclassified=1))
    assert (unclassified.known, unclassified.score, unclassified.upper) == (False, 5, 10)


def test_every_retrieved_award_lands_in_exactly_one_group():
    rows = {f"A{i}": _row(f"A{i}", f"R{i % 3}", 100 * i) for i in range(1, 8)}
    v, _ = rules.verify_intel(_intel(("A1", "same_work"), ("A2", "adjacent"), ("A3", "unrelated"), ("A4", "unknown"),
                                     ("A1", "adjacent"), ("FAKE", "same_work")), rows)
    groups = [v.incumbents, v.adjacent, v.unrelated, v.unclassified]
    ids = [a.award_id for g in groups for i in g for a in i.awards]
    assert sorted(ids) == sorted(rows) and len(ids) == len(set(ids))   # A5-A7 omitted -> unclassified


def test_unclassified_amounts_widen_the_value_score():
    rows = {"S": _row("S", "Northwind", 18_400_000), "U": _row("U", "Other", 3_100_000)}
    v, _ = rules.verify_intel(_intel(("S", "same_work")), rows)          # U retrieved but never labeled
    line = rules.scale_score(v, rules.load_profile())
    assert (line.known, line.score, line.upper) == (False, 5, 10)        # 18.4M alone: 5; with 3.1M: median 10.75M


async def test_skipped_incumbent_awards_send_the_decision_to_review(monkeypatch):
    # Claude labels only the adjacent pilot and skips both Northwind awards
    monkeypatch.setattr(fake_llm, "INTEL", fake_llm.INTEL | {"candidates": [
        {"award_id": "DEMO-36C10X24F0310", "label": "adjacent", "reason": "GenAI pilot."}]})
    trace = Trace("skip")
    async with orchestrator.connect(in_process=True) as client:
        r = await orchestrator.triage_one("DEMO-0001", client, trace, fake_llm_for(trace), as_of=date(2026, 12, 8))
    assert {a.award_id for u in r.intel.unclassified for a in u.awards} == {"DEMO-36C10X21F0091", "DEMO-36C10X22F0177"}
    lines = {l.dimension: l for l in r.decision.lines}
    assert (lines["competitive_position"].score, lines["competitive_position"].upper) == (5, 7)
    assert lines["scale_and_value"].known is False and r.intel.price_sample == []
    assert (r.decision.total, r.decision.total_max, r.decision.recommendation) == (68, 80, "needs_review")
    assert any(b.field == "award labels" for b in r.breaks)
    assert "could be competitors" in orchestrator.render_markdown(r)


# ---------- eval harness metrics ----------
def _load_eval_module(monkeypatch):
    import importlib.util
    import os

    # the harness pins its data source in the environment at import; let pytest restore it afterwards
    for k in ("TRIAGE_MODE", "TRIAGE_AWARD_SOURCE"):
        monkeypatch.setenv(k, os.environ.get(k, ""))
    spec = importlib.util.spec_from_file_location("run_evals", ROOT / "evals/run_evals.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_counts_errored_repetitions_as_misses(monkeypatch):
    ev = _load_eval_module(monkeypatch)
    labels = [{"notice_id": "A", "recommendation": "bid"}, {"notice_id": "B", "recommendation": "bid"},
              {"notice_id": "C", "recommendation": "no_bid"}]
    runs = {"A": [{"error": "timeout"}, {"got": "bid"}, {"got": "bid"}],   # first errored: miss on both
            "B": [{"got": "bid"}, {"error": "timeout"}, {"got": "bid"}],   # later errored: first hit, every miss
            "C": [{"got": "no_bid"}, {"got": "no_bid"}]}
    assert ev.agreement(labels, runs) == (2, 1)                           # out of 3, not out of the survivors


def test_eval_does_not_treat_unstated_as_none(monkeypatch):
    ev = _load_eval_module(monkeypatch)
    base = {"set_aside": "8a", "facility_clearance_required": True, "personnel_clearance": "ts_sci", "hosting": "none"}
    req = RequirementsExtraction.model_validate(fake_llm.REQUIREMENTS_2)   # hosting not_stated
    assert ev.constraint_checks(base, req)["hosting"] is False             # unstated is not "none"
    changed = base | {"label_change": {"hosting": "not_stated", "rationale": "SOW is silent"}}
    assert ev.constraint_checks(changed, req)["hosting"] is True
    silent = req.model_copy(update={"facility_clearance_level": "not_stated"})
    assert ev.constraint_checks(base, silent)["facility_clearance"] is False
    assert ev.constraint_checks(base | {"facility_clearance_required": False}, silent)["facility_clearance"] is False


async def test_pinned_date_reaches_every_award_search():
    trace = Trace("pin")
    async with orchestrator.connect(in_process=True) as client:
        r = await orchestrator.triage_one("DEMO-0001", client, trace, fake_llm_for(trace), as_of=date(2026, 12, 8))
    searches = [e["args"] for e in r.events if e.get("kind") == "tool_call" and e.get("tool") == "search_awards"]
    assert len(searches) >= 2 and all(a.get("as_of") == "2026-12-08" for a in searches)  # baseline and agent
    assert r.audit.as_of == "2026-12-08" and r.audit.awards_hash and r.audit.profile_hash
    trace2 = Trace("pin2")
    async with orchestrator.connect(in_process=True) as client:
        r2 = await orchestrator.triage_one("DEMO-0001", client, trace2, fake_llm_for(trace2), as_of=date(2026, 12, 8))
    assert (r2.audit.awards_hash, r2.audit.profile_hash) == (r.audit.awards_hash, r.audit.profile_hash)


# ---------- PDF passages: one page, several numbered sections ----------
def _text_pdf(pages: list[list[str]]) -> bytes:
    """A real text PDF (Helvetica, one text line per entry), so the test goes through pypdf the
    same way a downloaded PWS does. pypdf ends each line with a newline and leaves no blank lines."""
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        body = "BT /F1 10 Tf 14 TL 72 720 Td " + " ".join(f"({esc(line)}) Tj T*" for line in lines) + " ET"
        objs.append(f"<< /Length {len(body)} >>\nstream\n{body}\nendstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {len(objs)} 0 R "
                    "/Resources << /Font << /F1 3 0 R >> >> >>")
        kids.append(len(objs))
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    return out + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


PWS_PAGE_1 = [
    "3.1 Scope. The contractor shall modernize the benefits analytics platform and migrate",
    "records created during the last three years of operations to the new pipeline.",
    "2.5 Million records per day must be processed with full lineage.",  # starts like a heading; isn't one
    "3.2 Past Performance. Offerors shall submit up to three references for contracts of",
    "similar size, scope and complexity.",
    "3.3 Badging. PIV required.",
    "3.4 Travel. None.",  # too short to keep alone: stays with 3.3, never dropped
]
PWS_PAGE_2 = ["4.1 Security. All contractor personnel shall hold an active Secret clearance at award."]


async def _pdf_paragraphs(notice_id: str, pages: list[list[str]]) -> dict[str, str]:
    """Bytes on disk -> SamClient.get_documents -> MCP read_document -> the paragraphs the run uses."""
    from triage.config import settings
    from triage.llm import McpTools

    folder = settings.cache_dir / "sam" / "attachments" / notice_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pws.pdf").write_bytes(_text_pdf(pages))
    opps = settings.cache_dir / "sam" / "opportunities"
    opps.mkdir(parents=True, exist_ok=True)
    (opps / f"{notice_id}.json").write_text(json.dumps(
        {"noticeId": notice_id, "title": "PDF passages", "naicsCode": "541512", "resourceLinks": []}))
    async with orchestrator.connect(in_process=True) as client:
        tools = McpTools(client, Trace("pdf"))
        await tools.load()
        opp = await tools.call_json("t", "get_opportunity", {"notice_id": notice_id})
        pages_read, _ = await orchestrator.read_documents(tools, notice_id, opp["documents"])
    return {pid: text for t in pages_read for pid, text in orchestrator.PARA_LINE.findall(t)}


async def test_pdf_page_splits_at_section_headings_and_keeps_every_word():
    from triage.agents.grounding import normalize

    paras = await _pdf_paragraphs("PDF-SECTIONS", [PWS_PAGE_1, PWS_PAGE_2])
    assert list(paras) == ["pws#p1", "pws#p2", "pws#p3", "pws#p4"]
    assert paras["pws#p1"].startswith("3.1 Scope.") and "2.5 Million records per day" in paras["pws#p1"]
    assert paras["pws#p2"] == ("3.2 Past Performance. Offerors shall submit up to three references for "
                               "contracts of similar size, scope and complexity.")
    assert paras["pws#p3"] == "3.3 Badging. PIV required. 3.4 Travel. None."
    assert paras["pws#p4"].startswith("4.1 Security.")  # page boundary kept
    source = " ".join(PWS_PAGE_1 + PWS_PAGE_2)
    assert normalize(" ".join(paras.values())) == normalize(source)  # regrouped, nothing lost or edited
    assert await _pdf_paragraphs("PDF-SECTIONS-AGAIN", [PWS_PAGE_1, PWS_PAGE_2]) == paras  # same input, same ids


async def test_pdf_citation_resolves_to_its_own_section():
    from triage.agents.grounding import check_extraction
    from triage.schemas import Citation, Requirement

    paras = await _pdf_paragraphs("PDF-CITE", [PWS_PAGE_1, PWS_PAGE_2])
    wrapped = "migrate records created during the last three years"  # crosses a line break
    assert quote_found(wrapped, paras["pws#p1"])
    quote = "Offerors shall submit up to three references for contracts of similar size"
    req = rules.empty_extraction().model_copy(update={"requirements": [
        Requirement(id="R1", category="evaluation", text="Up to three similar references.",
                    citations=[Citation(paragraph_id="pws#p2", quote=quote)]),
        Requirement(id="R2", category="evaluation", text="Same quote, wrong section.",
                    citations=[Citation(paragraph_id="pws#p1", quote=quote)]),
        Requirement(id="R3", category="personnel", text="PIV badge.",
                    citations=[Citation(paragraph_id="pws#p3", quote="PIV required")]),
    ]})
    kept, _, breaks = check_extraction(req, paras)
    assert [r.id for r in kept.requirements] == ["R1", "R3"]  # the quote only verifies in 3.2's passage
    assert [b.field for b in breaks] == ["requirement R2"]


async def test_duration_in_another_section_cannot_set_the_past_performance_window():
    import io

    from pypdf import PdfReader
    from triage.data.documents import to_document

    paras = await _pdf_paragraphs("PDF-WINDOW", [PWS_PAGE_1, PWS_PAGE_2])
    assert rules.recency_window(paras) == (5, None)  # "last three years" is about data migration in 3.1

    # the same PDF as one block per page (parser version 1) took 3.1's duration as the window
    pdf = _text_pdf([PWS_PAGE_1, PWS_PAGE_2])
    old = to_document("pws", "PWS", "\n\n".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages))
    assert len(old.paragraphs) == 2 and rules.recency_window({p.id: p.text for p in old.paragraphs})[0] == 3

    # a window stated in the past performance section is still read, and cited there
    page = [line.replace("complexity.", "complexity, performed within the last two years.") for line in PWS_PAGE_1]
    paras = await _pdf_paragraphs("PDF-WINDOW-2", [page])
    years, cite = rules.recency_window(paras)
    assert years == 2 and cite.paragraph_id == "pws#p2" and cite.quote == "last two years"


async def test_resegmented_pdf_never_replays_an_older_answer(tmp_path):
    """The extractor's replay key covers the document text and its paragraph ids, so an answer
    saved for the old passages is not served for the new ones. Its citations would also fail the
    grounding check against the new passages."""
    import io

    from pypdf import PdfReader
    from triage.agents import extractor
    from triage.agents.grounding import check_extraction
    from triage.data.documents import extract_text, to_document

    pdf = _text_pdf([PWS_PAGE_1, PWS_PAGE_2])
    old = to_document("pws", "PWS", "\n\n".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages))
    new = to_document("pws", "PWS", extract_text("pws.pdf", pdf))
    fake = FakeAnthropic()
    llm = LLM(Trace("replay"), fake, cache=True, cache_dir=tmp_path)
    meta = {"noticeId": "PDF-REPLAY"}
    await extractor.extract(llm, meta, old.render())
    await extractor.extract(llm, meta, old.render())
    assert len(fake.messages.calls) == 1  # same passages: replayed
    await extractor.extract(llm, meta, new.render())
    assert len(fake.messages.calls) == 2  # new passages: asked again, not replayed

    # an old answer citing 3.2's words under the old id (the whole page) does not verify any more
    from triage.schemas import Citation, Requirement

    stale = rules.empty_extraction().model_copy(update={"requirements": [Requirement(
        id="R1", category="evaluation", text="Three references.",
        citations=[Citation(paragraph_id="pws#p1", quote="Offerors shall submit up to three references")])]})
    assert check_extraction(stale, {p.id: p.text for p in old.paragraphs})[0].requirements
    assert not check_extraction(stale, {p.id: p.text for p in new.paragraphs})[0].requirements


def test_txt_and_docx_paragraphs_are_unchanged():
    import io

    from docx import Document as Docx
    from triage.data.documents import extract_text, to_document

    # TXT: blank lines separate paragraphs; single newlines are not split, even before a heading
    txt = "3.1 Scope. The contractor shall modernize the platform.\n3.2 Past Performance. Up to three references.\n\nSection 4 covers security requirements in full."
    doc = to_document("t", "T", extract_text("pws.txt", txt.encode()))
    assert [p.text[:9] for p in doc.paragraphs] == ["3.1 Scope", "Section 4"]

    # DOCX: one paragraph per Word paragraph
    d = Docx()
    d.add_paragraph("3.1 Scope. The contractor shall modernize the platform.")
    d.add_paragraph("3.2 Past Performance. Offerors shall submit three references.")
    buf = io.BytesIO()
    d.save(buf)
    doc = to_document("w", "W", extract_text("pws.docx", buf.getvalue()))
    assert [p.id for p in doc.paragraphs] == ["w#p1", "w#p2"] and doc.paragraphs[1].text.startswith("3.2 Past")


# ---------- failed runs: the cause, not a wrapped exception ----------
def _sam_answers(monkeypatch, status: int, key: str = "SECRET-KEY-123") -> None:
    """Live SAM.gov that answers every request with one HTTP status, for the in-process server."""
    import httpx
    from types import SimpleNamespace

    import triage.data.sam as sam_mod

    real = sam_mod.settings
    monkeypatch.setattr(sam_mod, "settings", SimpleNamespace(
        live=True, sam_api_key=key, cache_dir=real.cache_dir, fixtures_dir=real.fixtures_dir))
    monkeypatch.setattr(sam_mod.httpx, "get", lambda url, **kw: httpx.Response(status, request=httpx.Request("GET", url)))


def _in_process(monkeypatch) -> None:
    """Entry points open a stdio server; point them at the in-process one so the patches apply."""
    real = orchestrator.connect
    monkeypatch.setattr(orchestrator, "connect", lambda in_process=False: real(in_process=True))


async def _web_run(notice_id: str) -> tuple[dict, str]:
    import asyncio

    import httpx
    from triage import web

    transport = httpx.ASGITransport(app=web.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        run_id = (await c.post(f"/api/runs/{notice_id}")).json()["run_id"]
        events = (await asyncio.wait_for(c.get(f"/api/runs/{run_id}/events"), 60)).text  # returns once the stream ends
        body = (await c.get(f"/api/runs/{run_id}")).json()
    await asyncio.sleep(0)
    assert not web._tasks  # the run's task was held while running and released after
    return body, events


def test_cli_unknown_notice_offline_exits_nonzero_with_the_reason(tmp_path):
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "TRIAGE_MODE": "offline",
           "TRIAGE_CACHE_DIR": str(tmp_path)}
    p = subprocess.run([sys.executable, "-m", "triage.cli", "run", "NOPE-404"], env=env, capture_output=True,
                       text=True, timeout=120)  # real stdio MCP server underneath
    assert p.returncode == 1
    assert p.stderr.strip().splitlines()[-1] == (
        "triage run failed: Could not fetch NOPE-404: it is not saved locally and offline mode is on. "
        "Pick a saved notice, or set TRIAGE_MODE=live with a SAM_API_KEY to fetch it.")
    assert "Traceback" not in p.stderr and "ExceptionGroup" not in p.stderr


async def test_web_unknown_notice_ends_the_stream_and_shows_the_reason():
    body, events = await _web_run("NOPE-404")  # real stdio MCP server underneath
    assert body["result"] is None
    assert body["error"].startswith("Could not fetch NOPE-404: it is not saved locally and offline mode is on.")
    assert '"kind": "failed"' in events and events.rstrip().endswith("event: end\ndata: {}")


QUOTA_MESSAGE = ("Could not fetch LIVE-QUOTA: the SAM.gov daily request limit for this API key is used up. "
                 "The limit resets tomorrow; saved notices still work.")


def test_cli_quota_failure_exits_nonzero_with_the_reason(monkeypatch, capsys):
    import sys

    from triage import cli

    _in_process(monkeypatch)
    _sam_answers(monkeypatch, 429)
    monkeypatch.setattr(sys, "argv", ["triage", "run", "LIVE-QUOTA"])
    try:
        cli.main()
        raise AssertionError("expected a failing exit")
    except SystemExit as exit_:
        assert exit_.code == 1
    err = capsys.readouterr().err
    assert err.strip().splitlines()[-1] == f"triage run failed: {QUOTA_MESSAGE}"
    assert "SECRET-KEY-123" not in err and "Traceback" not in err


async def test_quota_and_outage_are_told_apart_and_never_show_the_key(monkeypatch):
    _in_process(monkeypatch)
    _sam_answers(monkeypatch, 429)
    body, events = await _web_run("LIVE-QUOTA")
    assert body["error"] == QUOTA_MESSAGE and "SECRET-KEY-123" not in events

    _sam_answers(monkeypatch, 503)
    body, events = await _web_run("LIVE-DOWN")
    assert body["error"] == ("Could not fetch LIVE-DOWN: SAM.gov returned HTTP 503. "
                             "Try again later; saved notices still work.")
    assert "SECRET-KEY-123" not in body["error"] + events and "api_key" not in body["error"] + events


async def test_web_model_stage_failure_still_returns_the_degraded_brief(monkeypatch):
    import triage.llm
    from fake_llm import FailingAnthropic

    _in_process(monkeypatch)
    monkeypatch.setattr(triage.llm, "AsyncAnthropic", lambda **kw: FailingAnthropic({"intel"}))
    body, _ = await _web_run("DEMO-0001")
    assert body["error"] is None and body["result"]["degraded"] == ["enrich"]  # a run, not a failure
    assert body["result"]["audit"]["extra"]["parser_version"] == "2"


# ---------- stage deadline, clean fallback notes, replay hardening ----------
def test_fallback_note_hides_pydantic_dump():
    from pydantic import ValidationError

    from triage import orchestrator
    from triage.schemas import RequirementsExtraction

    try:
        RequirementsExtraction.model_validate({})
    except ValidationError as exc:
        note = orchestrator._fallback_note(exc)
    assert "Claude's output didn't match the schema" in note
    assert "Field required" not in note and "type=missing" not in note

    timed = orchestrator._fallback_note(TimeoutError())
    assert f"{orchestrator.STAGE_DEADLINE_S}s" in timed


async def test_guarded_stage_deadline_uses_fallback(monkeypatch):
    import asyncio

    from triage import orchestrator
    from triage.trace import Trace

    monkeypatch.setattr(orchestrator, "STAGE_DEADLINE_S", 0.05)
    breaks, degraded = [], []

    async def hang():
        await asyncio.sleep(2)
        return "never"

    out = await orchestrator._guarded(Trace("deadline"), "extract", hang(), lambda: "fallback", breaks, degraded)
    assert out == "fallback" and degraded == ["extract"]
    assert breaks[0].found == "TimeoutError"
    assert "timed out" in breaks[0].note


async def test_corrupt_replay_file_is_a_miss_not_a_fallback(tmp_path):
    import json

    from pydantic import ValidationError
    from triage.llm import LLM
    from triage.schemas import RequirementsExtraction
    from triage.trace import Trace
    from fake_llm import FakeAnthropic

    agent, model, system, user = "extractor", "fake", "sys", "user for cache key"
    fake = FakeAnthropic()
    llm = LLM(Trace("cache"), fake, cache=True, cache_dir=tmp_path)
    key = llm._key(agent, model, system, user, RequirementsExtraction.__name__)
    path = tmp_path / f"{key}.json"
    path.write_text("{not-json")

    out = await llm.structured(agent, model, system, user, RequirementsExtraction, cache=True)
    assert isinstance(out, RequirementsExtraction)
    assert len(fake.messages.calls) == 1
    assert llm.cache_hits == []  # corrupt file must not count as a hit
    # corrupt entry replaced with a usable result under the same key
    saved = json.loads(path.read_text())
    assert RequirementsExtraction.model_validate(saved["output"]) == out

    # second call with the same inputs must replay the repaired file
    out2 = await llm.structured(agent, model, system, user, RequirementsExtraction, cache=True)
    assert out2 == out and len(fake.messages.calls) == 1 and llm.cache_hits == ["extractor"]


async def test_max_tokens_cut_off_skips_schema_retry():
    from types import SimpleNamespace

    import pytest
    from pydantic import ValidationError
    from triage.llm import LLM
    from triage.schemas import FitAssessment
    from triage.trace import Trace

    class CutOff:
        def __init__(self):
            self.messages = self
            self.calls = 0

        async def create(self, **kw):
            self.calls += 1
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text='{"coverage": [')],  # truncated JSON
                usage=SimpleNamespace(input_tokens=1, output_tokens=1, cache_read_input_tokens=0),
                stop_reason="max_tokens",
            )

    client = SimpleNamespace(messages=CutOff())
    llm = LLM(Trace("cut"), client, cache=False)
    with pytest.raises(ValidationError):
        await llm.structured("judge", "fake", "sys", "user", FitAssessment)
    assert client.messages.calls == 1  # no second attempt when stop_reason is max_tokens


async def test_web_search_error_is_not_shown_as_no_matches(monkeypatch):
    from types import SimpleNamespace

    import httpx
    from triage import web

    class FakeClient:
        async def call_tool(self, name, args):
            return SimpleNamespace(content=[SimpleNamespace(text='{"error":"QuotaError","detail":"SAM.gov daily quota reached for this key."}')])

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    monkeypatch.setattr(web.orchestrator, "connect", lambda: FakeClient())
    transport = httpx.ASGITransport(app=web.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        res = await c.get("/api/opportunities?keywords=peo")
    assert res.status_code == 502
    assert "quota" in res.json()["detail"].lower()
