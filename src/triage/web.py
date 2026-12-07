"""Demo UI backend: start a run, stream its trace over SSE, return the result."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from triage import orchestrator
from triage.llm import LLM
from triage.trace import Trace

app = FastAPI(title="Federal Opportunity Triage")
STATIC = Path(__file__).resolve().parents[2] / "web" / "static"
_runs: dict[str, dict] = {}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/opportunities")
async def opportunities(keywords: str | None = None):
    async with orchestrator.connect() as client:
        result = await client.call_tool("search_opportunities", {"keywords": keywords, "days_back": 60, "limit": 20})
    return [json.loads(c.text) for c in result.content if getattr(c, "text", None)]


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
            _runs[run_id]["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            queue.put_nowait(None)

    asyncio.create_task(go())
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
