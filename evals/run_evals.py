"""Score the pipeline against hand-labeled opportunities, and measure run-to-run stability.

    python evals/run_evals.py --mode scripted              # scripted LLM: checks the harness and code paths
    python evals/run_evals.py --mode replay                # saved Claude answers where available
    python evals/run_evals.py --mode fresh --repeat 3      # new Claude calls every time: measures variance

    --as-of 2026-12-08   pin "today" so day counts and the timeline gate are reproducible
    --repeat N           run each notice N times; reports score range and decision flips

Each mode writes its own report (evals/results/<time>-<mode>.md), so scripted, replayed and
fresh numbers are never mixed. Per repetition it records the award IDs USAspending returned,
the IDs the price estimate actually used, the median, every component score, the
recommendation, and how many steps failed or fell back.

Labels live in labels.jsonl. "recommendation" is the committed baseline label and is always
shown. A capture manager can add {"label_change": {"recommendation": ..., "rationale": ...}}
to record a different call; both are reported side by side, never silently swapped.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from triage import orchestrator, rules  # noqa: E402
from triage.config import settings  # noqa: E402
from triage.llm import LLM, PROMPT_VERSION  # noqa: E402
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


def selected_award_ids(r) -> list[str]:
    """IDs that fed the price estimate (new results), else the incumbents' awards (older results)."""
    sample = getattr(r.intel, "price_sample", None)
    if sample is not None:
        return [p.award_id for p in sample]
    return [a.award_id for i in r.intel.incumbents for a in i.awards]


def make_llm(mode: str, trace: Trace) -> LLM:
    if mode == "scripted":
        from fake_llm import FakeAnthropic

        return LLM(trace, FakeAnthropic(), cache=False)
    return LLM(trace, cache=(mode == "replay"))


async def run_once(label: dict, mode: str, as_of: date, client) -> dict:
    trace = Trace(orchestrator.new_run_id())
    try:
        r = await orchestrator.triage_one(label["notice_id"], client, trace, make_llm(mode, trace), as_of=as_of)
    except Exception as exc:  # noqa: BLE001 - an exception is a result to record, not a crash
        return {"id": label["notice_id"], "error": f"{type(exc).__name__}: {exc}"}
    d = r.decision
    return {
        "id": label["notice_id"],
        "got": d.recommendation,
        "total": d.total,
        "total_max": getattr(d, "total_max", d.total),
        "components": {l.dimension: (l.score if getattr(l, "known", True) else None) for l in d.lines}
        | {m: None for m in d.missing},
        "retrieved": list(getattr(r, "award_ids_seen", [])),
        "selected": selected_award_ids(r),
        "median": r.intel.comparable_median_usd,
        "errors": len(r.degraded),
        "breaks": len(r.breaks),
        "constraints": constraint_checks(label, r.requirements),
        "req_cites": (r.requirements_grounding.passed, r.requirements_grounding.checked),
        "brief": (r.narrative_grounding.passed, r.narrative_grounding.checked),
        "replayed": len(r.audit.cache_hits),
        "seconds": r.elapsed_s,
        "tokens": sum(u["input"] + u["output"] for u in r.cost["per_model"].values()),
    }


async def evaluate(mode: str, repeat: int, as_of: date) -> str:
    labels = [json.loads(l) for l in (ROOT / "evals" / "labels.jsonl").read_text().splitlines() if l.strip()]
    runs: dict[str, list[dict]] = {l["notice_id"]: [] for l in labels}
    async with orchestrator.connect(in_process=(mode == "scripted")) as client:
        for rep in range(repeat):
            for label in labels:
                res = await run_once(label, mode, as_of, client)
                res["rep"] = rep + 1
                runs[label["notice_id"]].append(res)

    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "n/a"  # noqa: E731
    money = lambda v: "n/a" if v is None else f"${v:,.0f}"  # noqa: E731
    what = {"scripted": "scripted stand-in, no API calls", "replay": "saved answers where available",
            "fresh": "new Claude calls every repetition"}[mode]
    L = [
        f"# Eval: {mode} · {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"- Mode: **{mode}** ({what})",
        f"- As of: {as_of.isoformat()} · repetitions: {repeat} · prompts {PROMPT_VERSION}",
        f"- Models: fast {settings.fast_model}, strong {settings.strong_model}",
        "",
        "## Per notice",
        "",
        "| Notice | Baseline label | Changed label | Decisions seen | Flips | Total range | Component ranges |",
        "|---|---|---|---|---|---|---|",
    ]
    agree_first = agree_all = n_ok = 0
    for label in labels:
        rs = [r for r in runs[label["notice_id"]] if "error" not in r]
        change = label.get("label_change") or {}
        if not rs:
            L.append(f"| {label['notice_id']} | {label['recommendation']} | {change.get('recommendation', '')} "
                     "| all errored | | | |")
            continue
        n_ok += 1
        decisions = Counter(r["got"] for r in rs)
        agree_first += rs[0]["got"] == label["recommendation"]
        agree_all += all(r["got"] == label["recommendation"] for r in rs)
        lo, hi = min(r["total"] for r in rs), max(r["total_max"] for r in rs)
        comps: dict[str, list] = {}
        for r in rs:
            for k, v in r["components"].items():
                comps.setdefault(k, []).append(v)
        comp_txt = "; ".join(
            f"{k.replace('_', ' ')} {min(x for x in v if x is not None)}–{max(x for x in v if x is not None)}"
            if any(x is not None for x in v) else f"{k.replace('_', ' ')} n/a" for k, v in comps.items())
        L.append(f"| {label['notice_id']} | {label['recommendation']} | {change.get('recommendation', '')} | "
                 f"{', '.join(f'{k}×{c}' for k, c in decisions.items())} | {'yes' if len(decisions) > 1 else 'no'} | "
                 f"{lo}–{hi} | {comp_txt} |")
        if change:
            L.append(f"|  | rationale for change: {change.get('rationale', '(none given)')} | | | | | |")

    L += ["", f"- Agreement with baseline label, first repetition: {agree_first}/{n_ok} ({pct(agree_first, n_ok)})",
          f"- Agreement with baseline label, every repetition: {agree_all}/{n_ok} ({pct(agree_all, n_ok)})", ""]

    L += ["## Per repetition", "",
          "| Notice | Rep | Got | Total | Components | Retrieved IDs | Selected IDs | Median | Errors | Breaks "
          "| Constraints | Req cites | Brief | Replayed | Sec |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for nid, rs in runs.items():
        for r in rs:
            if "error" in r:
                L.append(f"| {nid} | {r['rep']} | error: {r['error'][:80]} | | | | | | 1 | | | | | | |")
                continue
            comp = ", ".join(f"{k.split('_')[0]} {'n/a' if v is None else v}" for k, v in r["components"].items())
            misses = [k for k, v in r["constraints"].items() if not v]
            total = f"{r['total']}" if r["total"] == r["total_max"] else f"{r['total']}–{r['total_max']}"
            seen = f"{len(r['retrieved'])}: {', '.join(r['retrieved'][:4])}{'…' if len(r['retrieved']) > 4 else ''}"
            L.append(f"| {nid} | {r['rep']} | {r['got']} | {total} | {comp} | {seen} | "
                     f"{', '.join(r['selected']) or 'none'} | {money(r['median'])} | {r['errors']} | {r['breaks']} | "
                     f"{'all ok' if not misses else 'missed ' + ', '.join(misses)} | "
                     f"{r['req_cites'][0]}/{r['req_cites'][1]} | {r['brief'][0]}/{r['brief'][1]} | "
                     f"{r['replayed']} | {r['seconds']} |")
    ok = [r for rs in runs.values() for r in rs if "error" not in r]
    if ok:
        L += ["", f"- Median latency {round(statistics.median(r['seconds'] for r in ok), 1)}s, "
                  f"median tokens {statistics.median(r['tokens'] for r in ok):.0f}"]
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["scripted", "replay", "fresh"], default="replay")
    p.add_argument("--fake", action="store_true", help="same as --mode scripted (kept for older docs)")
    p.add_argument("--fresh", action="store_true", help="same as --mode fresh (kept for older docs)")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    a = p.parse_args()
    mode = "scripted" if a.fake else "fresh" if a.fresh else a.mode
    report = asyncio.run(evaluate(mode, max(1, a.repeat), a.as_of))
    out = ROOT / "evals" / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{datetime.now():%Y%m%d-%H%M%S}-{mode}.md"
    path.write_text(report)
    print(report + f"\n\nSaved {path}")


if __name__ == "__main__":
    main()
