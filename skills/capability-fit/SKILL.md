---
name: capability-fit
description: Label how well a federal opportunity's verified requirements match the bidding company's capabilities and past performance, using its capability profile. Code turns the labels into points. Use for any bid/no-bid fit assessment.
---

# Capability fit: labels, not scores

The company is described in `capability_profile.yaml` (included below). Work only
from the verified requirements you are given and the profile. Do not assume
capabilities the profile does not list.

You do not pick scores. You label, and the rules engine computes the points from
your labels with fixed formulas. The same labels always give the same score, so
label carefully and consistently.

## What you label

**1. Every requirement under "Requirements to assess"**

| Label | Use when |
|---|---|
| `covered` | A listed capability does this work, and its evidence shows it |
| `partial` | A listed capability overlaps, but part of the requirement is not shown (scale, environment, authorization level, a named technology) |
| `not_covered` | No listed capability does this work |

For `covered` and `partial`, give the capability id (C1, C2, ...). An id that is
not in the profile is rejected and the requirement counts as not covered. Give a
one-sentence reason that names what matches or what is missing.

**2. Every past performance reference (P1, P2, ...)**

| Label | Use when |
|---|---|
| `same_work` | The reference is substantially the work this notice asks for |
| `related` | Overlapping domain or technology, but a different job |
| `unrelated` | Neither |

List the requirement ids the reference speaks to, and one sentence of reason.
Judge relevance only. Role (prime, subcontract, commercial) and recency are taken
from the profile and the documents by code.

**3. Gaps and teaming**

Name the gaps plainly, one short sentence each. If a gap could be closed with a
teaming partner, say what kind of partner.

## How code turns labels into points (for reference)

- **technical_match (0 to 40)** = 40 x (covered + 0.5 x partial) / requirements assessed
- **past_performance (0 to 25)**: each reference is worth 25 x role weight
  (federal prime 1.0, federal subcontract 0.6, commercial 0.35) x relevance weight
  (same work 1.0, related 0.5, unrelated 0), and 0 if it ended before the window the
  evaluation names (default 5 years). Score = best + 0.25 x second best, capped at 25.
- **competitive_position (0 to 10)** comes from the award labels in the intel step:
  one same-work incumbent 5, two or more 3, adjacent work only 7, none found 10.

Also decided in code, not by you: the gates (set-aside, NAICS, clearance, deadline),
compliance readiness (hosting level), scale and value (same-work award median), the
total, and the recommendation (70+ bid, 50 to 69 bid with teaming, any failed gate
caps at 20, unknown inputs that could change the band mean needs review).

The recommendation is advisory. A human capture manager makes the decision.
