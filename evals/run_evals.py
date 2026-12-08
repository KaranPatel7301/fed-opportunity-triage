"""Score the pipeline against hand-labeled opportunities, and measure run-to-run stability.

    python evals/run_evals.py --mode scripted              # scripted LLM: checks the harness and code paths
    python evals/run_evals.py --mode replay                # saved Claude answers where available
    python evals/run_evals.py --mode fresh --repeat 3      # new Claude calls every time: measures variance

    --as-of 2026-12-08   pin "today": day counts, the timeline gate, and the award search window
    --repeat N           run each notice N times; reports score range and decision flips
    --data fixtures      award rows from the bundled corpus only (default): fresh Claude calls are
                         compared on identical evidence, never on cached live rows
    --data live          live SAM.gov / USAspending (with their disk cache)

Each mode writes its own report (evals/results/<time>-<mode>.md), so scripted, replayed and
fresh numbers are never mixed. Per repetition it records the award IDs USAspending returned,
the IDs the price estimate actually used, the median, every component score, the
recommendation, and how many steps failed or fell back.

Labels live in labels.jsonl. The committed values are the baseline and are always shown. A
change goes in {"label_change": {"<field>": <new value>, ..., "rationale": "..."}}; the report
lists every change with its baseline value and rationale. Recommendation agreement is always
measured against the baseline label; extraction checks use the changed values.

Agreement counts every repetition: one that errored is a miss, not a dropped row. Extraction
checks are exact: a field the documents don't state ("not_stated") never matches an explicit
"none".
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]


def _data_flag() -> str:
    """Read --data before triage is imported: settings are fixed at import, and .env never
    overrides a variable that is already set."""
    for i, a in enumerate(sys.argv):
        if a == "--data" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith("--data="):
            return a.split("=", 1)[1]
    return "fixtures"


DATA = _data_flag()
if DATA == "fixtures":
    os.environ["TRIAGE_MODE"], os.environ["TRIAGE_AWARD_SOURCE"] = "offline", "fixtures"
elif DATA == "live":
    os.environ["TRIAGE_MODE"], os.environ["TRIAGE_AWARD_SOURCE"] = "live", "auto"

from triage import orchestrator, rules  # noqa: E402
from triage.config import settings  # noqa: E402
from triage.llm import LLM, PROMPT_VERSION  # noqa: E402
from triage.trace import Trace  # noqa: E402


def effective(label: dict) -> dict:
    change = {k: v for k, v in (label.get("label_change") or {}).items() if k != "rationale"}
    return label | change


def constraint_checks(label: dict, req) -> dict[str, bool]:
    """Only the fields the model extracts, compared exactly. A level the documents don't state
    (not_stated) matches only a label of not_stated: it is not "none", and for the facility
    clearance it is neither required nor not required."""
    lab = effective(label)
    f = req.facility_clearance_level
    return {
        "set_aside_text": rules.set_aside_from_text(req.set_aside_text) == lab["set_aside"],
        "facility_clearance": f != "not_stated" and lab["facility_clearance_required"] == (f != "none"),
        "personnel_clearance": lab["personnel_clearance"] == req.personnel_clearance_level,
        "hosting": lab["hosting"] == req.hosting_level,
    }


def agreement(labels: list[dict], runs: dict[str, list[dict]]) -> tuple[int, int]:
    """(first-repetition hits, every-repetition hits) against the baseline recommendation. An
    errored repetition is a miss; it never leaves the denominator, which is len(labels)."""
    first = every = 0
    for label in labels:
        reps = runs[label["notice_id"]]
        hit = [("error" not in r) and r["got"] == label["recommendation"] for r in reps]
        first += bool(hit) and hit[0]
        every += bool(hit) and all(hit)
    return first, every


def bounds(line) -> tuple[int, int, bool]:
    """(low, high, known) for a score line, including partly known ones."""
    if getattr(line, "known", True):
        return line.score, line.score, True
    up = getattr(line, "upper", None)
    return line.score, line.max_score if up is None else up, False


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


def labels_used(r) -> dict[str, list[str]]:
    """The model's labels that drove the points, compact enough for a table."""
    intel = r.intel
    awards = [f"{a.award_id.removeprefix('DEMO-')}={'skipped' if getattr(a, 'omitted', False) else a.label}"
              for g in ("incumbents", "adjacent", "unrelated", "unclassified") for i in getattr(intel, g, [])
              for a in i.awards]
    fit = getattr(r, "fit", None)
    by_id = {x.id: x for x in r.requirements.requirements}
    cov = [f"{c.requirement_id}={c.coverage}{'(' + c.capability_id + ')' if c.capability_id else ''}"
           f"[{by_id[c.requirement_id].category[:4] if c.requirement_id in by_id else '?'}]"
           for c in (fit.coverage if fit else [])]
    refs = [f"{x.reference_id}={x.relevance}" for x in (fit.references if fit else [])]
    return {"awards": awards, "coverage": cov, "references": refs}


async def run_once(label: dict, mode: str, as_of: date, client, save_dir: Path | None = None) -> dict:
    trace = Trace(orchestrator.new_run_id())
    try:
        r = await orchestrator.triage_one(label["notice_id"], client, trace, make_llm(mode, trace), as_of=as_of)
    except Exception as exc:  # noqa: BLE001 - an exception is a result to record, not a crash
        return {"id": label["notice_id"], "error": f"{type(exc).__name__}: {exc}"}
    if save_dir:  # the full run (labels, evidence, trace) for anyone who needs more than the table
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / f"{label['notice_id']}-{r.run_id}.json").write_text(r.model_dump_json(indent=1))
    d = r.decision
    return {
        "id": label["notice_id"],
        "got": d.recommendation,
        "total": d.total,
        "total_max": getattr(d, "total_max", d.total),
        "components": {l.dimension: bounds(l) for l in d.lines}
        | {m: (0, rules.MAX[m], False) for m in d.missing},
        "awards_hash": getattr(r.audit, "awards_hash", ""),
        "profile_hash": getattr(r.audit, "profile_hash", ""),
        "retrieved": list(getattr(r, "award_ids_seen", [])),
        "selected": selected_award_ids(r),
        "median": r.intel.comparable_median_usd,
        "fallbacks": len(r.degraded),
        "breaks": len(r.breaks),
        "constraints": constraint_checks(label, r.requirements),
        "req_cites": (r.requirements_grounding.passed, r.requirements_grounding.checked),
        "brief": (r.narrative_grounding.passed, r.narrative_grounding.checked),
        "replayed": len(r.audit.cache_hits),
        "labels": labels_used(r),
        "seconds": r.elapsed_s,
        "tokens": sum(u["input"] + u["output"] for u in r.cost["per_model"].values()),
    }


async def evaluate(mode: str, repeat: int, as_of: date, data: str, save_dir: Path | None = None) -> str:
    labels = [json.loads(l) for l in (ROOT / "evals" / "labels.jsonl").read_text().splitlines() if l.strip()]
    runs: dict[str, list[dict]] = {l["notice_id"]: [] for l in labels}
    async with orchestrator.connect(in_process=(mode == "scripted")) as client:
        for rep in range(repeat):
            for label in labels:
                res = await run_once(label, mode, as_of, client, save_dir)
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
        f"- Data: **{data}** (award source {settings.award_source}, mode {settings.mode})",
        f"- Models: fast {settings.fast_model}, strong {settings.strong_model}",
        "",
        "## Per notice",
        "",
        "| Notice | Baseline label | Changed label | Completed | Decisions seen | Flips | Total range "
        "| Component ranges (* = range or unknown in a run) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    n = len(labels)
    agree_first, agree_all = agreement(labels, runs)
    for label in labels:
        all_reps = runs[label["notice_id"]]
        rs = [r for r in all_reps if "error" not in r]
        change = label.get("label_change") or {}
        done = f"{len(rs)}/{len(all_reps)}"
        if not rs:
            L.append(f"| {label['notice_id']} | {label['recommendation']} | {change.get('recommendation', '')} "
                     f"| {done} | all errored | | | |")
            continue
        decisions = Counter(r["got"] for r in rs) + Counter({"error": len(all_reps) - len(rs)} if len(rs) < len(all_reps) else {})
        lo, hi = min(r["total"] for r in rs), max(r["total_max"] for r in rs)
        comps: dict[str, list] = {}
        for r in rs:
            for k, v in r["components"].items():
                comps.setdefault(k, []).append(v)
        comp_txt = "; ".join(
            f"{k.replace('_', ' ')} {min(v_[0] for v_ in v)}–{max(v_[1] for v_ in v)}"
            f"{'' if all(v_[2] for v_ in v) else '*'}" for k, v in comps.items())
        L.append(f"| {label['notice_id']} | {label['recommendation']} | {change.get('recommendation', '')} | {done} | "
                 f"{', '.join(f'{k}×{c}' for k, c in decisions.items())} | {'yes' if len(decisions) > 1 else 'no'} | "
                 f"{lo}–{hi} | {comp_txt} |")

    L += ["", f"- Agreement with baseline label, first repetition: {agree_first}/{n} ({pct(agree_first, n)})"
              " (an errored first repetition counts as a miss)",
          f"- Agreement with baseline label, every repetition: {agree_all}/{n} ({pct(agree_all, n)})"
              " (every repetition must complete and agree)", ""]
    changes = [(l["notice_id"], k, l.get(k), v, (l.get("label_change") or {}).get("rationale", "(none given)"))
               for l in labels for k, v in (l.get("label_change") or {}).items() if k != "rationale"]
    if changes:
        L += ["## Label changes (baseline kept above; extraction checks use the new value)", "",
              "| Notice | Field | Baseline | Now | Rationale |", "|---|---|---|---|---|"]
        L += [f"| {nid} | {k} | {old} | {new} | {why} |" for nid, k, old, new, why in changes]
        L.append("")
    ok_all = [r for rs in runs.values() for r in rs if "error" not in r]
    for nid, rs in runs.items():
        hashes = {(r["awards_hash"], r["profile_hash"]) for r in rs if "error" not in r}
        if len(hashes) > 1:
            L.append(f"- **{nid}: award rows or profile differed between repetitions** ({len(hashes)} distinct); "
                     "score differences may come from the evidence, not the model.")
    if ok_all and all(len({(r["awards_hash"], r["profile_hash"]) for r in rs if "error" not in r}) <= 1
                      for rs in runs.values()):
        L.append("- Evidence identical across repetitions for every notice (same award rows and profile hash).")
    L.append("")

    L += ["## Per repetition", "",
          "| Notice | Rep | Got | Total | Components | Retrieved IDs | Selected IDs | Median | Fallbacks | Breaks "
          "| Constraints | Req cites | Brief | Replayed | Awards / profile hash | Sec |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for nid, rs in runs.items():
        for r in rs:
            if "error" in r:
                L.append(f"| {nid} | {r['rep']} | error: {r['error'][:80]} | | | | | | | | | | | | | |")
                continue
            comp = ", ".join(f"{k.split('_')[0]} {lo_ if ok_ else f'{lo_}–{hi_}*'}"
                             for k, (lo_, hi_, ok_) in r["components"].items())
            misses = [k for k, v in r["constraints"].items() if not v]
            total = f"{r['total']}" if r["total"] == r["total_max"] else f"{r['total']}–{r['total_max']}"
            seen = f"{len(r['retrieved'])}: {', '.join(r['retrieved'][:4])}{'…' if len(r['retrieved']) > 4 else ''}"
            L.append(f"| {nid} | {r['rep']} | {r['got']} | {total} | {comp} | {seen} | "
                     f"{', '.join(r['selected']) or 'none'} | {money(r['median'])} | {r['fallbacks']} | {r['breaks']} | "
                     f"{'all ok' if not misses else 'missed ' + ', '.join(misses)} | "
                     f"{r['req_cites'][0]}/{r['req_cites'][1]} | {r['brief'][0]}/{r['brief'][1]} | "
                     f"{r['replayed']} | {r['awards_hash'][:8]} / {r['profile_hash'][:8]} | {r['seconds']} |")
    L += ["", "## Model labels per repetition (what drove the points)", "",
          "| Notice | Rep | Award labels | Requirement coverage (capability)[category] | References |",
          "|---|---|---|---|---|"]
    for nid, rs in runs.items():
        for r in rs:
            if "error" not in r:
                lab = r["labels"]
                L.append(f"| {nid} | {r['rep']} | {', '.join(lab['awards']) or 'none'} | "
                         f"{', '.join(lab['coverage']) or 'none'} | {', '.join(lab['references']) or 'none'} |")
    if save_dir:
        L += ["", f"Full runs saved in {save_dir.relative_to(ROOT) if save_dir.is_relative_to(ROOT) else save_dir}"]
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
    p.add_argument("--data", choices=["fixtures", "live"], default="fixtures",
                   help="fixtures: bundled award corpus only (default); live: SAM.gov and USAspending")
    a = p.parse_args()
    mode = "scripted" if a.fake else "fresh" if a.fresh else a.mode
    out = ROOT / "evals" / "results"
    out.mkdir(exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}-{mode}"
    report = asyncio.run(evaluate(mode, max(1, a.repeat), a.as_of, a.data, out / f"{stamp}-runs"))
    path = out / f"{stamp}.md"
    path.write_text(report)
    print(report + f"\n\nSaved {path}")


if __name__ == "__main__":
    main()
