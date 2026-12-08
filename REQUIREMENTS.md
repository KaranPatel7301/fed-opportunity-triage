# APX Frontier Labs Build Challenge: requirements tracker

Source: invite from Aditi Joyce (Accenture Federal Services), received 12/7/2026.
**Due: EOD Monday 12/14/2026.** Email the recruiter as soon as the build is done.

## What the brief asks for

| Requirement from the email | Where this repo meets it | Status |
|---|---|---|
| Agentic system built on Claude, Gemini, or GPT | Claude via the Anthropic API (`src/triage/llm.py`) | Done |
| Orchestration of multiple agents | Orchestrator runs 8 stages with three agents (extractor, intel with its own MCP tool loop, judge) and a code rules engine; extraction runs in parallel with the baseline award search (`orchestrator.py`) | Done |
| MCP server and/or client | Both: `mcp_server.py` (4 tools + 1 resource) and the orchestrator as MCP client over stdio | Done |
| Accessing data via APIs | SAM.gov Get Opportunities API and USAspending award search (`data/`) | Code done, needs live test with a key |
| Building skills | `skills/capability-fit/` (SKILL.md + profile), loaded by the judge | Done |
| "Not production-ready, but sufficient complexity" | Typed contracts, deterministic rules engine, citation and award checks, fallbacks per step, replay cache, audit record, tests | Done |

## What the interview needs (60 min)

**Part 1, 15 min: present.** Mostly live demo, code walkthrough, architecture. Slides optional.
- [x] Problem, users, expected impact: 4-slide deck drafted (impact and eval numbers are `[__]` placeholders until the live eval run)
- [ ] Live demo: UI run on a real SAM.gov opportunity, trace streaming, cited memo
- [x] Architecture diagram (`docs/architecture.md`, and slide 3)
- [ ] Code walkthrough path: `mcp_server.py` -> `orchestrator.py` -> `llm.py` -> `grounding.py`
- [ ] Explain model choices: Sonnet for extraction and the intel tool loop, Opus for the 3 judgment scores, code for everything else

**Part 2, 30 min: deep dive.** Be ready for:
- [ ] Why these agent boundaries (and what you'd merge or split)
- [ ] How hallucinations are caught (grounding check, fail closed) and what it misses
- [ ] Eval results on a labeled set (`evals/run_evals.py`: recommendation agreement, constraint extraction, citation verification, latency, tokens)
- [ ] Cost and latency per run, from the trace
- [ ] Federal deployment: data that can't leave the boundary, FedRAMP-authorized model hosting, audit logs, human approval
- [ ] SAM.gov quota (10 requests/day on a personal key with no role) and how caching handles it

**Part 3, 15 min: standard technical/behavioral.** No prep required.

## Build checklist for the week

- [ ] Get a SAM.gov public API key (sam.gov > Account Details). Check your daily limit on day one.
- [ ] Add `ANTHROPIC_API_KEY` and `SAM_API_KEY` to `.env`, run `TRIAGE_MODE=live triage scan --naics 541512`
- [ ] Cache 10 to 15 real opportunities, then switch back to offline mode for the demo
- [ ] Hand-label those opportunities in `evals/labels.jsonl` and run `python evals/run_evals.py` (harness done; `--fake` checks it without an API key)
- [x] Architecture diagram and slides
- [ ] Rehearse the 15 minutes twice, out loud, with a timer
- [ ] Push final code, email Aditi
