"""Demo UI backend: start a run, stream its trace over SSE, return the result."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from triage import orchestrator, rules
from triage.config import settings
from triage.llm import LLM
from triage.trace import Trace

app = FastAPI(title="Federal Opportunity Triage")
STATIC = Path(__file__).resolve().parents[2] / "web" / "static"
_runs: dict[str, dict] = {}
_tasks: set[asyncio.Task] = set()  # runs still in progress


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/opportunities")
async def opportunities(keywords: str | None = None):
    """No keywords: notices already saved locally, no SAM.gov request. Keywords: a live search
    (one SAM.gov request per new search per day; results are saved and show up here afterwards)."""
    async with orchestrator.connect() as client:
        if keywords:
            result = await client.call_tool("search_opportunities", {"keywords": keywords, "days_back": 60, "limit": 20})
        else:
            result = await client.call_tool("list_saved_opportunities", {})
    rows = [json.loads(c.text) for c in result.content if getattr(c, "text", None)]
    # MCP tools return an error object instead of crashing; surface it rather than "No matches."
    errors = [r for r in rows if isinstance(r, dict) and r.get("error") and not r.get("noticeId")]
    if errors and not any(isinstance(r, dict) and r.get("noticeId") for r in rows):
        e = errors[0]
        detail = e.get("detail") or e.get("error") or "search failed"
        raise HTTPException(status_code=502, detail=str(detail)[:300])
    rows = [r for r in rows if isinstance(r, dict) and r.get("noticeId")]
    triaged = ({m["notice"] for p in settings.runs_dir.glob("*.json") if (m := orchestrator.RUN_FILE.match(p.name))}
               if settings.runs_dir.exists() else set())
    # same code screen the scan uses (set-aside, NAICS, days left); the UI hides failures by default
    screen = {d.notice_id: d for d in rules.screen(rows, rules.load_profile()).decisions}
    for r in rows:
        r["triaged"] = r["noticeId"] in triaged
        d = screen.get(r["noticeId"])
        r["screen"] = {"pass": d.priority == "deep_triage", "reason": d.reason} if d else {"pass": True, "reason": ""}
    # already triaged first, then demo fixtures, then notices with documents, then soonest deadline
    rows.sort(key=lambda r: (not r["triaged"], not r.get("fixture"), not r.get("attachments"),
                             r.get("daysUntilDeadline") if r.get("daysUntilDeadline") is not None else 10**6))
    return rows


@app.get("/api/stages")
def stages():
    return [{"name": n, "by": by} for n, by in orchestrator.STAGES]


@app.post("/api/runs/{notice_id}")
async def start(notice_id: str, fresh: bool = False):
    run_id = orchestrator.new_run_id()
    trace = Trace(run_id)
    queue: asyncio.Queue = asyncio.Queue()
    trace.subscribers.append(queue)
    _runs[run_id] = {"trace": trace, "queue": queue, "result": None, "error": None}

    async def go():
        try:
            async with orchestrator.connect() as client:
                result = await orchestrator.triage_one(notice_id, client, trace, LLM(trace, cache=not fresh))
            orchestrator.save(result)
            _runs[run_id]["result"] = json.loads(result.model_dump_json())
            _runs[run_id]["result"]["markdown"] = orchestrator.render_markdown(result)
        except Exception as exc:  # surfaced to the UI instead of dying silently
            _runs[run_id]["error"] = orchestrator.failure_message(exc)
            trace.emit("orchestrator", "failed", summary=_runs[run_id]["error"])
        finally:
            queue.put_nowait(None)  # ends the event stream either way

    # the event loop keeps only a weak reference to tasks: hold one until the run finishes
    task = asyncio.create_task(go())
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return {"run_id": run_id}


@app.get("/api/runs/{run_id}/events")
async def events(run_id: str):
    if run_id not in _runs:
        raise HTTPException(404)
    queue = _runs[run_id]["queue"]

    async def stream():
        while (event := await queue.get()) is not None:
            yield f"data: {orchestrator.dumps_event(event)}\n\n"
        yield "event: end\ndata: {}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/api/runs/{run_id}")
def result(run_id: str):
    run = _runs.get(run_id)
    if not run:
        raise HTTPException(404)
    return {"result": run["result"], "error": run["error"], "cost": run["trace"].cost()}
