# Federal Opportunity Triage

A multi-agent system that reads new federal contract opportunities from SAM.gov and writes a
cited bid/no-bid brief for a capture team. Built on Claude and the Model Context Protocol.

![Demo UI](docs/demo-ui.png)

## The problem

Capture and business development teams at federal contractors check SAM.gov every day. Most
notices are a quick no, but finding the few worth pursuing means opening the solicitation,
reading a 40-page PWS for clearance, set-aside, and hosting requirements, and then looking up
who has the work today. That first-pass triage takes an analyst roughly an hour per serious
opportunity, and it is the same reading every time.

**Users:** capture managers and BD analysts at small and mid-size federal contractors.
**Output:** a one-screen brief with a recommendation, the hard constraints, fit gaps, likely
incumbents, and questions for the contracting officer. Every factual line links to the
paragraph or award record it came from, so the analyst can check it in seconds.
The recommendation is advisory; a person makes the bid decision.

## How it works

```
search -> screener -> [extractor || intel agent] -> fit scorer (skill) -> memo writer -> grounding check
```

- **MCP server** (`src/triage/mcp_server.py`): `search_opportunities`, `get_opportunity`,
  `read_document`, `search_awards`, plus the capability profile as a resource. Wraps the SAM.gov
  and USAspending APIs with a disk cache.
- **Orchestrator** (`src/triage/orchestrator.py`): launches the server over stdio as an MCP
  client and runs the agents. Extraction and competitive intel run in parallel.
- **Agents** (`src/triage/agents/`): each returns a typed Pydantic model via a forced tool call.
  The intel agent runs its own tool loop and decides what to search.
- **Skill** (`skills/capability-fit/`): the scoring rubric and company profile, loaded by the
  fit scorer and screener.
- **Grounding check** (`agents/grounding.py`): verifies in code that every quoted citation
  exists in the cited paragraph and every award id came back from USAspending. One revision,
  then unverified claims are removed.

Details and design tradeoffs: [docs/architecture.md](docs/architecture.md).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env            # add ANTHROPIC_API_KEY

triage run DEMO-0001            # one opportunity, trace in the terminal
triage serve                    # UI at http://127.0.0.1:8000
pytest                          # full pipeline with a scripted LLM, no API key needed
```

Live data: add `SAM_API_KEY` to `.env` and set `TRIAGE_MODE=live`. A personal SAM.gov key with
no role is limited to 10 requests per day, so every response is cached under `.cache/` and
reused. `triage scan --naics 541512 --top-k 3` searches, screens, and deep-triages the best few.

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
