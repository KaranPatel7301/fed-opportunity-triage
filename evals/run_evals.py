"""Score the pipeline against hand-labeled opportunities.

    python evals/run_evals.py            # real Claude calls
    python evals/run_evals.py --fake     # scripted LLM, checks the harness itself

Add a line to labels.jsonl for each real opportunity you cache and label by hand.
Metrics:
  recommendation   - agreement with your bid / bid_with_teaming / no_bid label
  constraints      - set-aside, NAICS, facility clearance, hosting level extracted correctly
  citations        - share of requirement citations that verify against the source text
  memo claims      - share verified on first draft, and how many had to be removed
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

from triage import orchestrator  # noqa: E402
from triage.llm import LLM  # noqa: E402
from triage.trace import Trace  # noqa: E402


def constraint_checks(label: dict, req) -> dict[str, bool]:
    fcl_required = req.facility_clearance.strip().lower() not in {"none", "n/a", "not required", ""}
    hosting = (req.hosting_compliance or "").lower()
    return {
        "set_aside": label["set_aside"].lower() in (req.set_aside or "").lower(),
        "naics": label["naics"] == (req.naics or "").strip(),
        "facility_clearance": label["facility_clearance_required"] == fcl_required,
        "hosting": label["hosting_compliance"] in hosting if label["hosting_compliance"] else "fedramp" not in hosting,
    }


async def evaluate(fake: bool) -> str:
    labels = [json.loads(l) for l in (ROOT / "evals" / "labels.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    async with orchestrator.connect(in_process=fake) as client:
        for label in labels:
            trace = Trace(orchestrator.new_run_id())
            llm = None
            if fake:
                from fake_llm import FakeAnthropic

                llm = LLM(trace, FakeAnthropic())
            try:
                r = await orchestrator.triage_one(label["notice_id"], client, trace, llm)
            except Exception as exc:
                rows.append({"id": label["notice_id"], "error": f"{type(exc).__name__}: {exc}"})
                continue
            checks = constraint_checks(label, r.requirements)
            first_check = next(e for e in r.events if e["agent"] == "grounding" and e["summary"].startswith("memo:"))
            passed, total = map(int, first_check["summary"].split(": ")[1].split(" ")[0].split("/"))
            rows.append(
                {
                    "id": label["notice_id"],
                    "expected": label["recommendation"],
                    "got": r.fit.recommendation,
                    "score": r.fit.total_score,
                    "constraints": checks,
                    "req_cites": (r.requirements_grounding.passed, r.requirements_grounding.checked),
                    "memo_first": (passed, total),
                    "removed": len(r.memo_grounding.removed_claims),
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
        f"- Hard-constraint extraction: {sum(cons)}/{len(cons)} ({pct(sum(cons), len(cons))})",
        f"- Requirement citations verified: {pct(sum(a for a, _ in rc), sum(b for _, b in rc))}",
        f"- Memo claims verified on first draft: {pct(sum(a for a, _ in mf), sum(b for _, b in mf))}",
        f"- Claims removed after revision: {sum(r['removed'] for r in ok)}",
        f"- Median latency: {round(statistics.median([r['seconds'] for r in ok]), 1) if ok else 'n/a'}s, "
        f"median tokens: {statistics.median([r['tokens'] for r in ok]) if ok else 'n/a'}",
        "",
        "| Notice | Expected | Got | Score | Constraints | Req cites | Memo 1st draft | Removed | Sec |",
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
    p.add_argument("--fake", action="store_true")
    a = p.parse_args()
    report = asyncio.run(evaluate(a.fake))
    out = ROOT / "evals" / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{datetime.now():%Y%m%d-%H%M%S}{'-fake' if a.fake else ''}.md"
    path.write_text(report)
    print(report + f"\n\nSaved {path}")


if __name__ == "__main__":
    main()
