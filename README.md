# Federal Opportunity Triage

A multi-agent system that reads new federal contract opportunities from SAM.gov and writes a
cited bid/no-bid brief for a capture team. Built on Claude and the Model Context Protocol.

![Demo UI](docs/demo-ui.png)

## The problem

Capture and business development teams at federal contractors check SAM.gov every day. Most
notices are a quick no, but finding the few worth pursuing means opening the solicitation,
reading a 40-page PWS for clearance, set-aside, and hosting requirements, and then looking up
who has the work today. That first pass is the same reading every time, for every notice.

**Users:** capture managers and BD analysts at small and mid-size federal contractors.
**Output:** a one-screen brief with a recommendation, the hard constraints, fit gaps, likely
incumbents, and questions for the contracting officer. Every factual line links to the
paragraph or award record it came from, so the analyst can check it in seconds.
The recommendation is advisory; a person makes the bid decision.

## How it works

Built like a reconciliation pipeline. Claude is called for understanding only: reading the PWS,
labeling past awards (same work, adjacent, unrelated), and labeling how each requirement and
reference matches the company. Claude never picks a number. Code checks every label against the
source, turns labels into points with fixed formulas, and writes the brief. Every disagreement or
failed check is logged as a break, and missing data gives a score range instead of a guess.

| # | Stage | Who |
|---|---|---|
| 1 | Ingest documents through the MCP server | code |
| 2 | Normalize SAM.gov metadata (the system of record) | code |
| 3 | Extract requirements, plus the exact clause for each clearance and hosting level | model |
| 4 | Reconcile: verify every quote word for word, check each clause states its level, compare with metadata | code |
| 5 | Enrich: baseline award search, intel agent labels awards, code prices same-work awards only | code + model |
| 6 | Score: gates and every point in code; Opus labels requirement coverage and references | code + model |
| 7 | Write the brief from verified data (templates) | code |
| 8 | Verify every claim again; remove anything unverified | code |

- **MCP server** (`src/triage/mcp_server.py`): `search_opportunities`, `list_saved_opportunities`,
  `get_opportunity`, `read_document`, `search_awards`, plus the capability profile as a resource.
- **Rules engine** (`src/triage/rules.py`): normalize, reconcile, verify awards, gates, scoring
  formulas, missing-data bounds. No model calls.
- **Agents** (`src/triage/agents/`): extractor (Sonnet), intel (Sonnet, MCP tool loop), judge (Opus).
  These are the only model calls. Each has a deterministic fallback.
- **Skill** (`skills/capability-fit/`): labeling rules and the company profile (capability and
  reference ids the judge must cite).
- **Replay cache + audit record**: same inputs give the same output; every run records its
  input hash, prompt version, models and breaks.

Details, including the scoring formulas and the fallback for each step: [docs/architecture.md](docs/architecture.md).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env            # add ANTHROPIC_API_KEY

triage run DEMO-0001            # one opportunity, trace in the terminal
triage serve                    # UI at http://127.0.0.1:8000
pytest                          # full pipeline with a scripted LLM, no API key needed
# Offline wiring check: the fake LLM returns fixed answers, so scripted agreement with
# evals/labels.jsonl is not expected to be 100%. Use --mode fresh for live Claude.
python evals/run_evals.py --mode scripted --repeat 3 --as-of 2026-12-08
python evals/run_evals.py --mode fresh --repeat 3 --as-of 2026-12-08      # live Claude, 3 reps
```

Live data: add `SAM_API_KEY` to `.env` and set `TRIAGE_MODE=live`. A personal SAM.gov key with
no role is limited to 10 requests per day, so every response is cached under `.cache/` and
reused. `triage scan --naics 541512 --top-k 3` searches, screens, and deep-triages the best few.
For reproducible offline awards (the bundled 5-row corpus), set `TRIAGE_AWARD_SOURCE=fixtures`.

Use with Claude Desktop by adding the server to its MCP config:

```json
{ "mcpServers": { "fed-contracting-data": {
    "command": "/path/to/.venv/bin/python", "args": ["-m", "triage.mcp_server"],
    "env": { "PYTHONPATH": "/path/to/fed-opportunity-triage/src" } } } }
```

## Data note

`fixtures/` holds **synthetic** demo opportunities and fictional award records so the project
runs offline. They are labeled as such in the data and do not describe real solicitations or
companies.
