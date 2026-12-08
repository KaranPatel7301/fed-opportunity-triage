"""Command line entry points.

    triage run DEMO-0001            # deep triage one opportunity
    triage scan --keywords "data"   # search, screen, deep triage the best few
    triage serve                    # demo UI at http://localhost:8000
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from triage import orchestrator
from triage.trace import Trace


async def _run(notice_id: str) -> None:
    trace = Trace(orchestrator.new_run_id())
    trace.echo = True
    async with orchestrator.connect() as client:
        result = await orchestrator.triage_one(notice_id, client, trace)
    path = orchestrator.save(result)
    print("\n" + orchestrator.render_markdown(result))
    print(f"\nSaved {path}\nUsage: {result.cost}")


async def _scan(keywords: str | None, naics: str | None, top_k: int) -> None:
    trace = Trace(orchestrator.new_run_id())
    trace.echo = True
    async with orchestrator.connect() as client:
        screened, results = await orchestrator.scan(client, trace, keywords, naics, top_k)
    for d in screened.decisions:
        print(f"  {d.priority:<12} {d.notice_id}  {d.reason}")
    total = 0.0
    for r in results:
        orchestrator.save(r)
        d = r.decision
        score = d.total if d.total_max in (None, d.total) else f"{d.total} to {d.total_max}"
        print(f"\n{r.notice_id} (run {r.run_id}): {d.recommendation} ({score}) {r.narrative.headline}")
        print(f"  usage: {r.cost}")
        total += r.cost.get("total_usd") or 0
    print(f"\nTotal across {len(results)} runs: ${total:.4f}")


def main() -> None:
    p = argparse.ArgumentParser(prog="triage")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("notice_id")
    s = sub.add_parser("scan")
    s.add_argument("--keywords")
    s.add_argument("--naics")
    s.add_argument("--top-k", type=int, default=3)
    v = sub.add_parser("serve")
    v.add_argument("--port", type=int, default=8000)
    a = p.parse_args()

    if a.cmd in ("run", "scan"):
        try:
            asyncio.run(_run(a.notice_id) if a.cmd == "run" else _scan(a.keywords, a.naics, a.top_k))
        except Exception as exc:  # noqa: BLE001 - one readable line and a failing exit code, not a traceback
            print(f"\ntriage {a.cmd} failed: {orchestrator.failure_message(exc)}", file=sys.stderr)
            raise SystemExit(1) from None
    else:
        import uvicorn

        uvicorn.run("triage.web:app", host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
