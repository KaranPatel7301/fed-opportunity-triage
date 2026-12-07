"""Run trace: every LLM call, tool call, and check, with tokens and timing.

The same events feed the CLI log, the saved run file, and the live UI stream.
"""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from typing import Any

from triage.config import settings


class Trace:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self.started = time.monotonic()
        self.events: list[dict[str, Any]] = []
        self.usage: dict[str, dict[str, int]] = defaultdict(lambda: {"input": 0, "output": 0, "cache_read": 0, "calls": 0})
        self.subscribers: list[asyncio.Queue] = []
        self.echo = False

    def emit(self, agent: str, kind: str, **data: Any) -> None:
        event = {"t": round(time.monotonic() - self.started, 2), "agent": agent, "kind": kind, **data}
        self.events.append(event)
        if self.echo:
            detail = data.get("summary") or data.get("tool") or ""
            print(f"[{event['t']:>6.2f}s] {agent:<12} {kind:<12} {detail}")
        for q in self.subscribers:
            q.put_nowait(event)

    def stage(self, name: str, status: str, summary: str = "", **data: Any) -> None:
        """Pipeline stage boundary; the UI builds its stage list from these."""
        self.emit(name, "stage", status=status, summary=summary or status, **data)

    def add_usage(self, model: str, usage: Any) -> None:
        u = self.usage[model]
        u["input"] += getattr(usage, "input_tokens", 0) or 0
        u["output"] += getattr(usage, "output_tokens", 0) or 0
        u["cache_read"] += getattr(usage, "cache_read_input_tokens", 0) or 0
        u["calls"] += 1

    def cost(self) -> dict[str, Any]:
        total, known = 0.0, True
        per_model = {}
        for model, u in self.usage.items():
            pin, pout = settings.price(model)
            if pin is None or pout is None:
                known = False
                per_model[model] = {**u, "usd": None}
                continue
            usd = (u["input"] * pin + u["output"] * pout) / 1_000_000
            total += usd
            per_model[model] = {**u, "usd": round(usd, 4)}
        return {"per_model": per_model, "total_usd": round(total, 4) if known else None}

    def elapsed(self) -> float:
        return round(time.monotonic() - self.started, 2)
