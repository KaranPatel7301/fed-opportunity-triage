---
name: capability-fit
description: Score how well a federal opportunity fits the bidding company, using its capability profile and a fixed rubric. Use for any bid/no-bid fit assessment.
---

# Capability fit scoring

You are scoring one federal opportunity against the company described in
`capability_profile.yaml` (included below). Work only from the extracted
requirements you are given and the profile. Do not assume capabilities the
profile does not list.

## Step 1: hard gates (any failure means the score is capped at 20)

Check each gate and report pass, fail, or unknown:

1. **Eligibility**: the set-aside matches the company's status and certifications.
   A small business can bid Total Small Business; it cannot bid 8(a), SDVOSB,
   WOSB, or HUBZone set-asides without that certification.
2. **NAICS**: the company is registered under the opportunity's NAICS code.
3. **Clearance**: the facility clearance and personnel clearance levels the
   opportunity requires do not exceed what the company holds.
4. **Timeline**: at least 10 days remain before the response deadline.

## Step 2: weighted fit (0 to 100)

| Dimension | Weight | What earns full marks |
|---|---|---|
| Technical match | 40 | Each major requirement maps to a listed core capability with evidence |
| Past performance | 25 | Recent, relevant references the evaluation criteria will reward |
| Compliance readiness | 15 | Security and hosting requirements (e.g. FedRAMP level) already met |
| Scale and value | 10 | Contract size within max_comfortable_contract_value_usd |
| Competitive position | 10 | No entrenched incumbent, or a clear angle against one |

For each dimension give a score, the requirement ids it is based on, and one
sentence of reasoning. Name gaps plainly; a gap the team can close with a
teaming partner should say so.

## Step 3: recommendation

- **bid**: no gate fails and weighted score of 70 or more
- **bid_with_teaming**: no gate fails, score between 50 and 69, and the gaps are closable with a partner
- **no_bid**: any gate fails, or score under 50

The recommendation is advisory. A human capture manager makes the decision.
