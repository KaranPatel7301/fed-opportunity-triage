"""Command line entry points.

    triage run DEMO-0001            # deep triage one opportunity
    triage scan --keywords "data"   # search, screen, deep triage the best few
    triage serve                    # demo UI at http://localhost:8000
"""

from __future__ import annotations

import argparse
import asyncio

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
    for r in results:
        orchestrator.save(r)
        score = "not scored" if r.decision.missing else r.decision.total
        print(f"\n{r.notice_id}: {r.decision.recommendation} ({score}) {r.narrative.headline}")
    print(f"\nUsage: {trace.cost()}")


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

    if a.cmd == "run":
        asyncio.run(_run(a.notice_id))
    elif a.cmd == "scan":
        asyncio.run(_scan(a.keywords, a.naics, a.top_k))
    else:
        import uvicorn

        uvicorn.run("triage.web:app", host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
