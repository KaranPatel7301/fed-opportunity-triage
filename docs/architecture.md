# Architecture

Built like a reconciliation pipeline. Claude is called for understanding only: reading the PWS,
picking out incumbents, and three judgment scores. Everything else, including screening and the
brief's text, is deterministic code. Every disagreement or failed check is logged as a break.

```mermaid
flowchart LR
  subgraph O["Orchestrator (MCP client)"]
    I[1 Ingest<br/>code] --> N[2 Normalize<br/>code]
    N --> E[3 Extract<br/>model]
    E --> R[4 Reconcile<br/>code]
    R --> EN[5 Enrich<br/>code + model]
    EN --> S[6 Score<br/>code + model]
    S --> W[7 Write<br/>code]
    W --> V[8 Verify<br/>code]
  end
  subgraph M["MCP server: fed-contracting-data"]
    T1[search_opportunities] & T2[get_opportunity] & T3[read_document] & T4[search_awards]
  end
  O <-- stdio --> M
  T1 & T2 & T3 --> SAM[(SAM.gov)]
  T4 --> USA[(USAspending)]
```

## Stages

| # | Stage | Who | Input | Output | Checks |
|---|---|---|---|---|---|
| 1 | Ingest | code | notice id | metadata, paragraphs `[pws#p5]` | input hash for the audit record |
| 2 | Normalize | code | SAM.gov metadata | `Facts` (system of record) | set-aside code mapped to a category |
| 3 | Extract | model (Sonnet) | documents | `RequirementsExtraction` | strict JSON schema, enums for levels |
| 4 | Reconcile | code | extraction + Facts | cleaned requirements, breaks | every quote must exist in its paragraph; set-aside, NAICS, deadline compared with Facts |
| 5 | Enrich | code + model (Sonnet) | baseline award search + intel agent | `VerifiedIntel` | unknown award ids dropped; totals, range, median computed from raw rows |
| 6 | Score | code + model (Sonnet) | requirements, intel, profile | `Decision` | gates, compliance, scale in code; 3 model scores clamped; total and recommendation in code |
| 7 | Write | code | everything above | `Narrative` | templates over verified data; same inputs give the same words |
| 8 | Verify | code | narrative | final narrative | every quote and award id checked again; anything unverified removed |

## What code decides vs what the model decides

| Code (deterministic) | Model (bounded) |
|---|---|
| Set-aside, NAICS, deadline, days left | Reading requirements out of the PWS |
| Eligibility, NAICS, clearance, timeline gates | Which extra award searches to run, which awards are the same work |
| Compliance readiness (hosting level vs experience) | Technical match (0 to 40) |
| Scale and value (median comparable vs comfort limit) | Past performance (0 to 25) |
| All dollar figures | Competitive position (0 to 10) |
| Total, cap, recommendation | Whether every citation and award id is real | |
| Screening search results | |
| The brief's text | |

## Determinism and audit

- **Replay cache**: each model call is keyed on prompt version + agent + model + full input.
  Same inputs replay the saved output with no API call, so reruns are identical. "Fresh run" in
  the UI, `TRIAGE_LLM_CACHE=0`, or `--fresh` in evals forces a new call.
- **Audit record** on every run: input hash, prompt version, model per stage, cache hits, number of
  decisions made by code vs model, every break. Saved under `runs/`.
- **Data cache**: SAM.gov personal keys are limited (10 requests a day without a role), so every
  SAM.gov and USAspending response is cached to disk and reused.

## Design choices worth defending

| Choice | Why | Tradeoff |
|---|---|---|
| Data behind an MCP server | Agents don't know where data lives; swap the server for an internal system. Works in Claude Desktop as is. | One more process |
| SAM.gov metadata as system of record | Structured fields beat a model's reading of the same fact | Metadata can lag an amendment; that's why mismatches go to `needs_review` |
| Baseline award search in code | Every run has the same floor of evidence, even if the agent searches poorly | One extra API call |
| Structured outputs + Pydantic | Every handoff validated; one retry with the error | Schema design matters |
| Code-based grounding, not an LLM judge | Deterministic, free, explainable | Can't tell if a real quote supports a wrong conclusion |
| Sonnet for reading, Opus for the 3 judgment scores | Extraction and tool loops are high volume; the scores are where judgment quality matters | Two models to evaluate |
| Brief written by code, not a model | Same inputs give the same words; nothing in the brief can be invented | Less fluent prose |

## Fallbacks, one per step

| Step | If it fails | Result |
|---|---|---|
| SAM.gov search / opportunity | Error object from the MCP tool | Run stops with a clear message; a scan skips that opportunity and continues |
| Description or attachment | Skipped, logged as a break | Run continues with the documents it has |
| USAspending | Error object | No comparables; scale scored as unknown |
| Extract (model) | Empty extraction | Clearance and hosting gates unknown; compliance not scored; outcome `needs_review` |
| Intel (model) | Incumbents ranked by award value from the baseline search, in code | Confidence `low` |
| Judge (model) | No judgment scores | Outcome `needs_review` unless a gate fails (then `no_bid`) |
| Any model call | SDK retries 429 and 5xx with backoff first | |
