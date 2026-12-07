---
name: capability-fit
description: Judge how well a federal opportunity fits the bidding company on the dimensions that need judgment (technical match, past performance, competitive position), using its capability profile. Use for any bid/no-bid fit assessment.
---

# Capability fit: the judgment part

The company is described in `capability_profile.yaml` (included below). Work only
from the requirements and award data you are given and the profile. Do not assume
capabilities the profile does not list.

## What is already decided in code (do not redo it)

The rules engine has already computed these from structured data:

- **Gates**: eligibility (set-aside vs certifications), NAICS registration,
  clearance levels, and days to the deadline. Any failed gate caps the total at 20.
- **Compliance readiness (15)**: required hosting level vs the level delivered.
- **Scale and value (10)**: median comparable award vs the comfort limit.
- **Total and recommendation**: bid at 70+, bid_with_teaming at 50 to 69, else no_bid.

You will see those results. Use them for context, but do not change or re-score them.

## What you score

| Dimension | Range | Full marks when |
|---|---|---|
| technical_match | 0 to 40 | Each major technical requirement maps to a listed core capability with evidence |
| past_performance | 0 to 25 | Recent, relevant references that the stated evaluation criteria will reward |
| competitive_position | 0 to 10 | No entrenched incumbent, or a clear, specific angle against one |

Anchor points so scores are consistent from run to run:

- technical_match: 36+ only if every technical requirement maps to a capability;
  subtract about 5 for each major requirement with no matching capability.
- past_performance: no federal references at all scores 10 or less; federal
  subcontract references only, 12 to 18; relevant federal prime references, 19+.
- competitive_position: one or more incumbents doing this exact work at this
  agency scores 3 to 5; incumbents on adjacent work only, 6 to 8; none found, 8 to 10.

For each dimension, list the requirement ids your score rests on and give one or two
sentences of reasoning. Name the gaps plainly. If a gap could be closed with a
teaming partner, say what kind of partner.

The recommendation is advisory. A human capture manager makes the decision.
