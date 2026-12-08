# Talk track: why I built this and how it works

Notes for the APX Frontier Labs interview. Written to be said out loud, not read.

## The one-liner

"I built a pipeline that reads new federal contract opportunities and writes a cited
bid/no-bid brief for a capture team. I built it the way I build reconciliation systems at
JPMorgan: code owns everything structured data can answer, the model only reads free text
and makes judgment calls, and every disagreement between sources gets logged as a break."

## Why this problem

- **It's real work at a firm like AFS.** Capture and BD teams check SAM.gov every day. Most
  notices are a quick no, but you only find the few worth pursuing by reading the PWS for
  set-aside, clearances and hosting level, then looking up who has the work today on USAspending.
- **The data is public and has real APIs.** SAM.gov and USAspending meant I could build against
  live government data instead of a toy dataset.
- **It needs a model, but mistakes are expensive.** Reading a 40-page PWS is exactly what LLMs
  are good at. But if the system says "bid" on an 8(a) set-aside you aren't eligible for, or
  misses a TOP SECRET facility clearance, someone wastes weeks on a proposal. So the interesting
  part isn't getting a model to write a memo. It's boxing the model in so it can't make those mistakes.

## Who it's for and the impact

- **Users:** capture managers and BD analysts at small and mid-size federal contractors.
- **What they get:** one screen with the recommendation, a breakdown of every check and who made
  it (code or model), the hard constraints, likely incumbents with real award numbers, and the
  questions to send the contracting officer. Every factual line links to its source.
- **Impact:** first-pass triage in about a minute instead of reading every notice by hand. Real
  numbers come from the eval: `[__%]` agreement with my own bid/no-bid labels on `[__]` real
  opportunities, `[__]` seconds and `[$__]` per opportunity.
- **The human still decides.** The brief is advisory.

## How it connects to me

**The reconciliation engine at JPM.** I work on a reconciliation engine that keeps client and
advisor records in sync across systems: tens of millions of records a day, FastAPI, Pydantic,
SQLAlchemy, Kafka. A few rules from that work shaped this build directly:

| Recon rule I already work by | Where it shows up here |
|---|---|
| One system of record wins | SAM.gov metadata is the system of record for set-aside, NAICS and deadline. If the PWS text disagrees, the gate uses the metadata and the mismatch is logged. |
| Every mismatch is a break with a resolution | Every failed check becomes a break: `removed`, `auto_corrected`, or `needs_review`. The UI lists them. |
| Never trust upstream arithmetic | The model names incumbents and award ids. Code looks up the raw USAspending rows and computes every dollar figure itself. |
| Typed contracts between stages | Every stage hands off a Pydantic model, so bad data fails at the boundary instead of three steps later. |
| Runs are replayable and auditable | Each run records an input hash, prompt version and models. Same inputs replay the same outputs from cache. |

**The MCP layer at JPM.** I built an MCP layer that gives an agent a fixed set of approved tools
so bankers and clients can query data, with token-based checks before anything is answered. This
project uses the same pattern: the agents never touch SAM.gov directly, they go through an MCP
server with four tools. Swapping in an agency's internal contract system means swapping the
server, not the agents.

**Working with the users.** At JPM I worked directly with a pod of bankers on the reporting
automations they needed. That's the same loop a capture team would want: sit with them, see
what they actually check, and encode it.

**Model choice.** Sonnet for reading the PWS and the intel tool loop, Opus for the three judgment
scores. That's the same split I use at work: the cheaper model for high-volume structured work,
the strong model where judgment quality matters. The brief itself is written by code.

## The design principle

> Code decides anything structured data can answer. The model reads and judges. Everything it
> says gets checked before the next stage sees it.

| # | Stage | Who | What happens |
|---|---|---|---|
| 1 | Ingest | code | MCP `get_opportunity` and `read_document`; documents split into numbered paragraphs |
| 2 | Normalize | code | SAM.gov metadata into typed Facts: set-aside category, NAICS, deadline, days left, agency |
| 3 | Extract | model | PWS text into typed requirements, each with a verbatim quote; clearance and hosting as fixed enums |
| 4 | Reconcile | code | Every quote checked against its paragraph; extracted fields compared with Facts; breaks logged |
| 5 | Enrich | code + model | Code always runs a baseline award search; the intel agent may search more and names incumbents; code verifies ids and recomputes totals |
| 6 | Score | code + model | Code: 4 gates, compliance (15), scale (10). Model: technical match (40), past performance (25), competitive position (10), clamped to range. Code: total and recommendation |
| 7 | Write | code | The brief is assembled from verified data by templates. Same inputs, same words |
| 8 | Verify | code | Every cited quote and award id checked again; anything unverified is removed |

## Where mistakes come from and what catches them

| Failure mode | What catches it |
|---|---|
| Model invents or misquotes a line from the PWS | Citation check in code (stage 4 and 8). Dropped and logged. |
| Model invents an award id or incumbent | Award id must appear in rows USAspending actually returned. Dropped and logged. |
| Contract value estimated from unrelated awards | The agent names which awards are comparable; code verifies them and computes the range from only those rows. The baseline search uses the buying office (e.g. Navy), not the whole department. |
| Too little in the documents to judge | Zero extracted requirements means the judgment step is skipped and the result is `needs_review`. |
| Model gets the dollar math wrong | It never does the math. Totals, ranges and median are computed from raw rows. |
| Model misreads the set-aside or NAICS | Gates read SAM.gov metadata, not model output. A disagreement becomes a `needs_review` break. |
| Model says "bid" on something we're not eligible for | Eligibility, NAICS, clearance and timeline gates are code. Any failure caps the score at 20 and forces no-bid. |
| Model scores outside the rubric | Clamped to range in code, logged as `auto_corrected`. |
| A model writes something persuasive but wrong | No model writes the brief. Code assembles it from checked data, and model phrases that appear (requirement text, gaps) are labeled. |
| Two runs give different answers | Replay cache keyed on prompt version and inputs. Rerunning is identical and free; "Fresh run" forces a new call. |
| Claude is down or a call fails | SDK retries with backoff, then a deterministic fallback for that step, logged as a break. A failed gate still forces no-bid; missing judgment scores give `needs_review`, never a guess. |
| Score lands right on a threshold | Code flags it as borderline (within 3 points of 50 or 70), so a person looks closer. |

Every one of these has a test that plants the mistake and checks the pipeline catches it
(`tests/test_system.py::test_pipeline_catches_every_planted_mistake`).

## Where variability is allowed, and why

Only three places, and each is bounded:

1. **Reading free text** (extract): no rules engine can read a PWS. Bounded by a strict schema,
   enums for levels, and verbatim citations.
2. **Choosing what to search** (enrich): finding the right incumbent needs judgment. Bounded by a
   code-run baseline search and verification of every id.
3. **Three judgment scores** (score): technical fit and past performance can't be computed. Bounded
   by anchor points in the skill and range clamps.

Screening, every decision, every number, and the brief's wording are code.

## Questions they'll probably ask

**Why not let one agent do the whole thing?** Because I couldn't tell you which parts to trust.
Splitting by "structured vs judgment" means every number in the brief has an owner, and the
owner for most of them is code.

**Why MCP instead of calling the APIs directly?** It separates data access from reasoning. The
same server works in Claude Desktop with no changes, and in a federal setting you'd swap SAM.gov
for an internal system without touching the agents.

**What does the grounding check miss?** It proves a quote exists, not that it supports the
claim. A real quote used for a wrong conclusion gets through. Next step would be a judge model on
a sample, measured against my own labels, before trusting it more broadly.

**What went wrong while building it?** My first version forced Claude to answer through a
specific tool with `tool_choice`. The current models reject that, so the first real run failed
on the first call. I moved single-shot agents to structured outputs with a JSON schema and kept
Pydantic validation on my side, and changed the tool loop to nudge instead of force.

**How would this run inside an agency?** Model calls through a FedRAMP-authorized endpoint the
agency already uses, the MCP server pointed at internal data, audit logs kept per run (input hash,
prompt version, models, every break), and the bid decision staying with a person.

**Cost and latency?** Three model calls per opportunity, plus one or two more if the intel agent
searches. The screen over search results is code, so it's free and instant, and deep triage only
runs on opportunities that pass it. Replays from cache cost nothing.

**What happens if Claude is down?** Every model step has a fallback that's pure code. Extraction
fails: gates that need the documents go to "unknown" and the outcome is `needs_review`. Intel fails:
incumbents are ranked by award value from the baseline search. The brief never depends on a model:
it's always built by code from verified data. Gates from SAM.gov metadata still work, so an ineligible
opportunity is still a no-bid even with no model at all. There's a test that turns every model
step off and checks the result is safe.

**Why isn't this a chatbot?** The user's job is a decision on each opportunity, not a
conversation. A fixed pipeline gives the same structure every time, an audit trail, and a place
for every check. A chat box would make the output depend on how someone phrased the question. If
an analyst wants to ask follow-ups, the MCP server already plugs into Claude Desktop, so they can
chat over the same data and tools without me building a chat UI. That's the advantage of putting
the data behind MCP.

**What would you build next?** Labels from a real capture team, a judge-model check on claim
support, and amendment tracking, since solicitations change after posting.

## 15-minute demo plan

| Time | What to show |
|---|---|
| 0:00 to 2:00 | Slide 2: the problem, the users, why mistakes are expensive |
| 2:00 to 4:00 | Slide 3: the 8 stages, code vs model |
| 4:00 to 9:00 | Live UI: run a real opportunity. Point at stages lighting up, then the decision breakdown and who decided each line |
| 9:00 to 11:00 | Run DEMO-0002 to show a hard no-bid from gates alone, then show the breaks panel |
| 11:00 to 14:00 | Code: `rules.py` (gates, verify_intel), `orchestrator.py` (stages), `grounding.py` |
| 14:00 to 15:00 | Slide 4: eval numbers and what I'd do next |
