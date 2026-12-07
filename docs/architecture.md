# Architecture

```mermaid
flowchart LR
  subgraph Client["Orchestrator (MCP client)"]
    S[Screener<br/>Sonnet] --> O{per opportunity}
    O --> E[Extractor<br/>Sonnet, structured]
    O --> I[Intel agent<br/>Sonnet, tool loop]
    E --> G1[Grounding check<br/>code]
    E --> F[Fit scorer<br/>Sonnet + skill]
    I --> F
    F --> W[Memo writer<br/>Opus]
    W --> G2[Grounding check<br/>code]
    G2 -- issues --> W
    G2 --> M[Cited memo]
  end
  subgraph Server["MCP server: fed-contracting-data"]
    T1[search_opportunities]
    T2[get_opportunity]
    T3[read_document]
    T4[search_awards]
    R1[(capability profile resource)]
  end
  Client <-- stdio --> Server
  T1 & T2 & T3 --> SAM[(SAM.gov API)]
  T4 --> USA[(USAspending API)]
  SAM & USA -.-> C[(disk cache + fixtures)]
```

## One run, step by step (DEMO-0001)

1. `get_opportunity` returns metadata and the document list (`desc`, `pws`).
2. `read_document` returns each document as numbered paragraphs, e.g. `[pws#p5] 3.2 Automated Reconciliation...`.
3. Extractor and intel start together (`asyncio.gather`):
   - Extractor makes one structured call and returns `RequirementsExtraction`, where every requirement carries `{paragraph_id, quote}`.
   - Intel calls `search_awards(agency=VA, naics=541512)` on its own, reads the rows, maybe searches again, then submits `CompetitiveIntel` with exact award ids.
4. A code check confirms each requirement quote appears in its paragraph.
5. The fit scorer loads `skills/capability-fit` as its system prompt and returns gates and dimension scores. `enforce_rubric` recomputes the total and the recommendation in code.
6. The writer (Opus) drafts the memo. The code check verifies every citation and every award id against what USAspending actually returned. Failures go back to the writer once. Whatever still fails is removed and listed (fail closed).
7. The orchestrator writes the scorer's recommendation onto the memo, so the writer can't overrule the rubric.

## Design choices worth defending

| Choice | Why | Tradeoff |
|---|---|---|
| Data behind an MCP server | Agents don't know where data lives. Swap SAM.gov for an agency's internal system by swapping the server. Also works in Claude Desktop as is. | One more process and hop |
| Deterministic fetch, agentic search | Fetching a known notice needs no judgment; finding an incumbent does | Less "agentic" on paper, more predictable |
| Forced `submit` tool with Pydantic schemas | Every handoff is validated; one automatic retry with the validation error | Schema design matters a lot |
| Code-based grounding instead of an LLM judge | Deterministic, free, explainable; catches fabricated quotes and award ids | Can't catch a real quote used to support a wrong conclusion |
| Sonnet for extraction, Opus for the memo | Most tokens are in extraction and tool loops; only the synthesis needs the stronger model | Two models to evaluate |
| Rubric hard rules in code | Gates and thresholds are policy, not model judgment | Rubric changes need a code change |
| Cache + fixtures first | SAM.gov personal keys are capped at 10 requests/day; demo can't depend on the network | Cached data goes stale |
