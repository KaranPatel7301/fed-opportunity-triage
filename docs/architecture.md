# Architecture

Built like a reconciliation pipeline. Claude is called for understanding only: reading the PWS,
labeling award rows, and labeling how requirements and references match the company. Claude never
picks a number. Code turns labels into points with the formulas below, and everything else,
including screening and the brief's text, is deterministic code. Every disagreement or failed
check is logged as a break.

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
    T1[search_opportunities] & T5[list_saved_opportunities] & T2[get_opportunity] & T3[read_document] & T4[search_awards]
  end
  O <-- stdio --> M
  T1 & T2 & T3 --> SAM[(SAM.gov)]
  T5 --> CACHE[(local cache)]
  T4 --> USA[(USAspending)]
```

## Stages

| # | Stage | Who | Input | Output | Checks |
|---|---|---|---|---|---|
| 1 | Ingest | code | notice id | metadata, paragraphs `[pws#p5]` | input hash for the audit record |
| 2 | Normalize | code | SAM.gov metadata | `Facts` (system of record) | set-aside code mapped to a category |
| 3 | Extract | model (Sonnet) | every page of every document | `RequirementsExtraction` | strict JSON schema, enums for levels, a clause for each clearance and hosting level |
| 4 | Reconcile | code | extraction + Facts | cleaned requirements, breaks | every quote must exist word for word in its paragraph; each clearance/hosting clause must state its level or the level becomes unknown; set-aside, NAICS, deadline compared with Facts |
| 5 | Enrich | code + model (Sonnet) | baseline award search + intel agent | `VerifiedIntel` | each award labeled same work / adjacent / unrelated / unknown; unknown or repeated ids dropped; incumbents grouped by the row's recipient; only same-work rows with an amount are priced |
| 6 | Score | code + model (Opus) | verified requirements, intel, profile | `Decision` | gates, compliance, scale in code; Opus labels coverage and references against profile ids; code checks the ids and computes every point; total, bounds and recommendation in code |
| 7 | Write | code | everything above | `Narrative` | templates over verified data; same inputs give the same words |
| 8 | Verify | code | narrative | final narrative | every quote and award id checked again; anything unverified removed |

## What code decides vs what the model decides

| Code (deterministic) | Model (labels only, every label checked) |
|---|---|
| Set-aside, NAICS, deadline, days left | Reading requirements and the clearance/hosting clauses out of the documents |
| Eligibility, NAICS, clearance, timeline gates | Which extra award searches to run; each award: same work, adjacent, unrelated, unknown |
| Every point in every score line (formulas below) | Each technical requirement: covered, partial, not covered, and by which capability id |
| All dollar figures, incumbents, price sample | Each past performance reference: same work, related, unrelated |
| Total, bounds, cap, recommendation | Gaps and teaming suggestions (shown as judgments) |
| Whether every citation, clause and id is real | |
| Screening search results, the brief's text | |

## Scoring formulas (rules.py)

All points are rounded half up. Same labels and data in, same score out.

| Line | Max | Formula | Unknown when |
|---|---|---|---|
| Technical match | 40 | 40 x (covered + 0.5 x partial) / verified technical and personnel requirements | no labels (judge failed) or no verified technical requirements |
| Past performance | 25 | each reference = 25 x role (prime 1.0, sub 0.6, commercial 0.35) x relevance (same 1.0, related 0.5, unrelated 0), and 0 if it ended before the window the documents name (default 5 years); score = best + 0.25 x second, capped at 25 | no labels |
| Compliance readiness | 15 | hosting level required vs delivered: at or below 15, up to two steps short 6, more 2; "none required" 15 | hosting not stated, or documents not read |
| Scale and value | 10 | median of the price sample (same-work awards with an amount): within comfort limit 10, up to 1.5x 5, above 0 | empty price sample |
| Competitive position | 10 | same-work incumbents: none and no adjacent 10, adjacent only 7, one 5, two or more 3 | awards not reviewed (intel failed) |

**Missing data.** Each unknown line counts 0 in the total and full marks in `total_max`.
If both land in the same band (70+ bid, 50 to 69 bid with teaming, under 50 no bid) that band
is the outcome. If they straddle a threshold, the outcome is `needs_review`.

**Gates.** A failed gate (set-aside, NAICS, clearance, under 10 days left) is always `no_bid`,
capped at 20. An unresolved gate is `needs_review` while a bid is still possible. An unstated
facility clearance counts as none only when the verified personnel level is unclassified (none
or public trust), because a facility clearance exists to cover classified access.

**Labels are checked before they count.** A coverage label for a requirement that wasn't
verified is dropped; a capability or reference id not in the profile earns nothing; a skipped
requirement counts as not covered; each correction is a break.

## Determinism and audit

- **Replay cache**: each model call is keyed on prompt version + agent + model + full input.
  Same inputs replay the saved output with no API call, so reruns are identical. "Fresh run" in
  the UI, `TRIAGE_LLM_CACHE=0`, or `--fresh` in evals forces a new call.
- **Audit record** on every run: input hash, prompt version, model per stage, cache hits, number of
  decisions made by code and labels made by the model, every break. Saved under `runs/` with a
  `schema_version`; results saved before version 2 still load and are marked legacy, because their
  scores were picked by the model and their field and price evidence was never stored.
- **Data cache**: SAM.gov personal keys are limited (10 requests a day without a role), so every
  SAM.gov and USAspending response is cached to disk and reused.
- **Pinned evidence**: a run with an as-of date pins the award search window to that date for
  the baseline search and the agent's searches alike. The audit records hashes of the award rows
  retrieved and of the profile and skill the judge saw, alongside the notice and document hash.
  Evals default to `--data fixtures` (the bundled award corpus, never a cached live response), and
  `evals/compare_revisions.py` runs an older revision and this one on that same corpus and
  profile, so fresh-model differences can't hide evidence differences.

## Design choices worth defending

| Choice | Why | Tradeoff |
|---|---|---|
| Data behind an MCP server | Agents don't know where data lives; swap the server for an internal system. Works in Claude Desktop as is. | One more process |
| SAM.gov metadata as system of record | Structured fields beat a model's reading of the same fact | Metadata can lag an amendment; that's why mismatches go to `needs_review` |
| Baseline award search in code | Every run has the same floor of evidence, even if the agent searches poorly | One extra API call |
| Structured outputs + Pydantic | Every handoff validated; one retry with the error | Schema design matters |
| Code-based grounding, not an LLM judge | Deterministic, free, explainable | Can't tell if a real quote supports a wrong conclusion |
| Labels from the model, points from code | Two runs that agree on the labels can't disagree on the score, and every point traces to a requirement, reference or award id | Coarser than a free 0 to 40 judgment; the formulas need tuning against outcomes |
| Sonnet for reading, Opus for the fit labels | Extraction and tool loops are high volume; the fit labels are where judgment quality matters | Two models to evaluate |
| Brief written by code, not a model | Same inputs give the same words; nothing in the brief can be invented | Less fluent prose |

## Fallbacks, one per step

| Step | If it fails | Result |
|---|---|---|
| SAM.gov search / opportunity | Error object from the MCP tool | Run stops with a clear message; a scan skips that opportunity and continues |
| Description or attachment | Skipped, logged as a break | Run continues with the documents it has |
| Long document | Read page by page up to 160k characters | Anything unread is named in a break and told to the extractor |
| Attachment download | Recorded in `_manifest.json` | Next run retries only the failures; still-missing files are reported every run |
| USAspending | Error object | No price sample; scale unknown |
| Extract (model) | Empty extraction | Clearance gate and compliance unknown; outcome `needs_review` |
| Intel (model) | Retrieved awards kept unclassified (no invented labels) | Never incumbents, never priced; competitive position and scale scored as a range |
| Judge (model) | No labels | Technical match and past performance unknown; `needs_review` unless the bounds or a failed gate settle it |
| Any model call | SDK retries 429/5xx (4 attempts, 60s timeout each); each stage capped at 120s | Deterministic fallback for that stage; run continues |
