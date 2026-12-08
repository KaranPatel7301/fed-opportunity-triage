"""Score the pipeline against hand-labeled opportunities.

    python evals/run_evals.py            # real Claude calls
    python evals/run_evals.py --fake     # scripted LLM, checks the harness itself

Add a line to labels.jsonl for each real opportunity you cache and label by hand.
Metrics:
  recommendation   - agreement with your bid / bid_with_teaming / no_bid label
  constraints      - set-aside, NAICS, facility clearance, hosting level extracted correctly
  citations        - share of requirement citations that verify against the source text
  brief claims     - share of brief claims that verify against sources
  fallbacks        - model steps that failed and used deterministic code instead
  breaks           - disagreements and failed checks the code caught
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from triage import orchestrator, rules  # noqa: E402
from triage.llm import LLM  # noqa: E402
from triage.trace import Trace  # noqa: E402


def constraint_checks(label: dict, req) -> dict[str, bool]:
    """Only the fields the model extracts. SAM.gov metadata fields are read by code and not scored here."""
    fcl_required = req.facility_clearance_level not in {"none", "not_stated"}
    hosting = req.hosting_level if req.hosting_level != "not_stated" else "none"
    return {
        "set_aside_text": rules.set_aside_from_text(req.set_aside_text) == label["set_aside"],
        "facility_clearance": label["facility_clearance_required"] == fcl_required,
        "personnel_clearance": label["personnel_clearance"] == req.personnel_clearance_level,
        "hosting": label["hosting"] == hosting,
    }


async def evaluate(fake: bool, fresh: bool) -> str:
    labels = [json.loads(l) for l in (ROOT / "evals" / "labels.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    async with orchestrator.connect(in_process=fake) as client:
        for label in labels:
            trace = Trace(orchestrator.new_run_id())
            if fake:
                from fake_llm import FakeAnthropic

                llm = LLM(trace, FakeAnthropic(), cache=False)
            else:
                llm = LLM(trace, cache=not fresh)
            try:
                r = await orchestrator.triage_one(label["notice_id"], client, trace, llm)
            except Exception as exc:
                rows.append({"id": label["notice_id"], "error": f"{type(exc).__name__}: {exc}"})
                continue
            checks = constraint_checks(label, r.requirements)
            rows.append(
                {
                    "id": label["notice_id"],
                    "expected": label["recommendation"],
                    "got": r.decision.recommendation,
                    "score": r.decision.total,
                    "constraints": checks,
                    "req_cites": (r.requirements_grounding.passed, r.requirements_grounding.checked),
                    "memo_first": (r.narrative_grounding.passed, r.narrative_grounding.checked),
                    "removed": len(r.narrative_grounding.removed_claims),
                    "fallbacks": ",".join(r.degraded) or "none",
                    "breaks": len(r.breaks),
                    "seconds": r.elapsed_s,
                    "tokens": sum(u["input"] + u["output"] for u in r.cost["per_model"].values()),
                    "usd": r.cost["total_usd"],
                }
            )

    ok = [r for r in rows if "error" not in r]
    agree = sum(r["expected"] == r["got"] for r in ok)
    cons = [v for r in ok for v in r["constraints"].values()]
    rc = [r["req_cites"] for r in ok]
    mf = [r["memo_first"] for r in ok]
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "n/a"  # noqa: E731

    lines = [
        f"# Eval run {datetime.now():%Y-%m-%d %H:%M} ({'scripted LLM' if fake else 'live Claude'})",
        "",
        f"- Opportunities: {len(rows)} ({len(rows) - len(ok)} errored)",
        f"- Recommendation agreement: {agree}/{len(ok)} ({pct(agree, len(ok))})",
        f"- Constraint extraction (model fields): {sum(cons)}/{len(cons)} ({pct(sum(cons), len(cons))})",
        f"- Requirement citations verified: {pct(sum(a for a, _ in rc), sum(b for _, b in rc))}",
        f"- Brief claims verified: {pct(sum(a for a, _ in mf), sum(b for _, b in mf))}",
        f"- Claims removed by the final check: {sum(r['removed'] for r in ok)}",
        f"- Breaks logged: {sum(r['breaks'] for r in ok)}",
        f"- Median latency: {round(statistics.median([r['seconds'] for r in ok]), 1) if ok else 'n/a'}s, "
        f"median tokens: {statistics.median([r['tokens'] for r in ok]) if ok else 'n/a'}",
        "",
        "| Notice | Expected | Got | Score | Constraints | Req cites | Brief verified | Removed | Sec |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['id']} | error: {r['error'][:80]} |||||||| ")
            continue
        misses = [k for k, v in r["constraints"].items() if not v]
        lines.append(
            f"| {r['id']} | {r['expected']} | {r['got']} | {r['score']} | "
            f"{'all ok' if not misses else 'missed ' + ', '.join(misses)} | {r['req_cites'][0]}/{r['req_cites'][1]} | "
            f"{r['memo_first'][0]}/{r['memo_first'][1]} | {r['removed']} | {r['seconds']} |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fake", action="store_true", help="scripted LLM; checks the harness itself")
    p.add_argument("--fresh", action="store_true", help="ignore the replay cache and call Claude again")
    a = p.parse_args()
    report = asyncio.run(evaluate(a.fake, a.fresh))
    out = ROOT / "evals" / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{datetime.now():%Y%m%d-%H%M%S}{'-fake' if a.fake else ''}.md"
    path.write_text(report)
    print(report + f"\n\nSaved {path}")


if __name__ == "__main__":
    main()
