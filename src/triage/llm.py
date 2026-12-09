"""Thin agent runtime over the Anthropic Messages API.

Two primitives, and every agent is built from one of them:

* ``structured``: one call using the API's structured outputs
  (``output_config.format`` = JSON schema built from a Pydantic model). The
  reply is validated by Pydantic; invalid output goes back once with the error.
* ``tool_loop``: the model may call MCP tools for several turns, then finishes
  by calling a ``submit`` tool. Current models reject forced ``tool_choice``,
  so the loop nudges instead: a turn with no tool call gets a reminder, and the
  last turn offers ``submit`` only.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, TypeVar

from anthropic import AsyncAnthropic
from mcp import Client
from pydantic import BaseModel, ValidationError

from triage.config import settings
from triage.trace import Trace

# bump when prompts or schemas change, so the replay cache doesn't serve stale outputs
PROMPT_VERSION = "2026-12-07.7"

T = TypeVar("T", bound=BaseModel)


_UNSUPPORTED = {"title", "default", "minLength", "maxLength", "minItems", "maxItems", "minimum", "maximum",
                "exclusiveMinimum", "exclusiveMaximum"}


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON schema -> the subset structured outputs accepts.

    Inlines $defs, sets additionalProperties false on every object, and drops
    numeric/length constraints (Pydantic still enforces them on the way back in).
    """
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            out = {k: walk(v) for k, v in node.items() if k not in _UNSUPPORTED}
            if isinstance(node.get("properties"), dict):  # field names are data, never stripped
                out["properties"] = {name: walk(sub) for name, sub in node["properties"].items()}
            if out.get("type") == "object":
                out["additionalProperties"] = False
                out.setdefault("properties", {})
            return out
        if isinstance(node, list):
            return [walk(n) for n in node]
        return node

    return walk(raw)


def _submit_tool(schema: type[BaseModel]) -> dict[str, Any]:
    return {
        "name": "submit",
        "description": f"Submit your final {schema.__name__}. Call this exactly once, when you are done.",
        "input_schema": schema.model_json_schema(),
    }


def _text(resp: Any) -> str:
    return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")


def _system(text: str) -> list[dict[str, Any]]:
    # long, stable system prompts (skill text, documents) are cached across calls
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


class McpTools:
    """Adapts an MCP client session into Anthropic tool definitions and calls."""

    def __init__(self, client: Client, trace: Trace, pinned: dict[str, dict[str, Any]] | None = None):
        """pinned: arguments forced onto every call of a tool, whoever makes it (e.g. the as-of date
        on award searches, so the agent's own searches use the same window as the baseline)."""
        self.client = client
        self.trace = trace
        self.pinned = pinned or {}
        self._defs: dict[str, dict[str, Any]] = {}
        self.history: list[tuple[str, dict[str, Any], str]] = []  # (tool, args, raw text)

    async def load(self) -> None:
        for t in (await self.client.list_tools()).tools:
            self._defs[t.name] = {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}

    def definitions(self, names: list[str]) -> list[dict[str, Any]]:
        return [self._defs[n] for n in names]

    async def call(self, agent: str, name: str, args: dict[str, Any]) -> str:
        args = {**args, **self.pinned.get(name, {})}
        self.trace.emit(agent, "tool_call", tool=name, args=args, summary=f"{name}({json.dumps(args)[:120]})")
        result = await self.client.call_tool(name, args)
        text = "\n".join(getattr(c, "text", "") for c in result.content)
        self.history.append((name, args, text))
        self.trace.emit(agent, "tool_result", tool=name, chars=len(text), is_error=bool(result.is_error))
        return text

    async def call_json(self, agent: str, name: str, args: dict[str, Any]) -> Any:
        args = {**args, **self.pinned.get(name, {})}
        self.trace.emit(agent, "tool_call", tool=name, args=args, summary=f"{name}({json.dumps(args)[:120]})")
        result = await self.client.call_tool(name, args)
        texts = [c.text for c in result.content if getattr(c, "text", None)]
        try:
            blocks = [json.loads(t) for t in texts]
        except json.JSONDecodeError:
            # the server raised instead of returning an error object; surface it as one
            return {"error": "ToolError", "detail": " ".join(texts)[:300] or "tool returned no content"}
        return blocks[0] if len(blocks) == 1 else blocks


def _is_opus(model: str) -> bool:
    return model == settings.strong_model or "opus" in model.lower()


def _thinking_for(model: str) -> dict[str, str]:
    """Model-specific thinking config verified against live Claude 5.5 APIs:
    Sonnet rejects type=disabled (use between_tools); Opus rejects between_tools and
    disabled (use adaptive + output_config.effort)."""
    if _is_opus(model):
        return {"type": "adaptive", "display": "omitted"}
    return {"type": "between_tools"}


def _output_config(model: str, schema: type[BaseModel]) -> dict[str, Any]:
    cfg: dict[str, Any] = {"format": {"type": "json_schema", "schema": strict_schema(schema)}}
    if _is_opus(model):
        cfg["effort"] = "low"  # keep judge latency under the stage deadline
    return cfg


class LLM:
    def __init__(self, trace: Trace, client: Any | None = None, cache: bool | None = None, cache_dir: Any = None):
        self.trace = trace
        self.cache_dir = cache_dir or settings.cache_dir / "llm"
        # 60s per attempt (was 180): with max_retries=4 and STAGE_DEADLINE_S=120, a hung call
        # falls back in ~2 minutes instead of hanging a fresh demo for tens of minutes.
        self.client = client or AsyncAnthropic(max_retries=4, timeout=60)
        self.cache = settings.llm_cache if cache is None else cache
        self.cache_hits: list[str] = []

    def fork(self, trace: Trace) -> "LLM":
        """Same API client and cache settings, separate trace: usage and cache hits are per run."""
        return LLM(trace, self.client, self.cache, self.cache_dir)

    # ---------- replay cache: makes reruns deterministic and free ----------
    def _key(self, *parts: Any) -> str:
        blob = json.dumps([PROMPT_VERSION, *parts], sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:24]

    def _load(self, agent: str, key: str) -> dict[str, Any] | None:
        path = self.cache_dir / f"{key}.json"
        if not (self.cache and path.exists()):
            return None
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError, json.JSONDecodeError):
            # Corrupt or half-written cache: miss, so the next successful call can replace it.
            self.trace.emit(agent, "cache_miss", summary="replay file unreadable; calling the model")
            return None
        self.cache_hits.append(agent)
        self.trace.emit(agent, "cache_hit", summary="replayed saved output (same inputs)")
        return data

    def _save(self, key: str, value: dict[str, Any]) -> None:
        if not self.cache:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{key}.json"
        tmp = self.cache_dir / f"{key}.json.tmp"
        tmp.write_text(json.dumps(value, default=str))
        tmp.replace(path)  # atomic on the same filesystem; avoids a truncated file on crash

    async def _create(self, agent: str, model: str, **kwargs: Any) -> Any:
        # anthropic 2.17+ dropped temperature on messages.create; low variance comes from
        # structured JSON schemas, code-owned scores, and the replay cache instead.
        self.trace.emit(agent, "llm_call", model=model, summary=model)
        resp = await self.client.messages.create(model=model, **kwargs)
        self.trace.add_usage(model, resp.usage)
        self.trace.emit(
            agent,
            "llm_done",
            model=model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            stop_reason=resp.stop_reason,
            summary=f"{resp.usage.input_tokens} in / {resp.usage.output_tokens} out",
        )
        return resp

    async def structured(
        self, agent: str, model: str, system: str, user: str, schema: type[T], max_tokens: int = 16000,
        cache: bool = True,
    ) -> T:
        key = self._key(agent, model, system, user, schema.__name__)
        if cache and (hit := self._load(agent, key)):
            return schema.model_validate(hit["output"])
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        for attempt in range(2):
            resp = await self._create(
                agent, model, system=_system(system), messages=messages,
                output_config=_output_config(model, schema),
                max_tokens=max_tokens, thinking=_thinking_for(model),
            )
            raw = _text(resp)
            try:
                out = schema.model_validate_json(raw)
                self.trace.emit(agent, "output", schema=schema.__name__, summary=f"valid {schema.__name__}")
                if cache:
                    self._save(key, {"output": out.model_dump()})
                return out
            except ValidationError as exc:
                self.trace.emit(agent, "invalid", errors=exc.error_count(), stop_reason=resp.stop_reason, summary=str(exc)[:200])
                # Same max_tokens again will just truncate again; fall through to the orchestrator fallback.
                if attempt == 1 or resp.stop_reason == "max_tokens":
                    raise
                messages += [
                    {"role": "assistant", "content": raw or "(empty)"},
                    {"role": "user", "content": f"That output failed validation:\n{exc}\nReturn the corrected JSON."},
                ]
        raise RuntimeError("unreachable")

    async def tool_loop(
        self,
        agent: str,
        model: str,
        system: str,
        user: str,
        tools: McpTools,
        allowed: list[str],
        schema: type[T],
        max_turns: int = 8,
        max_tokens: int = 8000,
        max_calls: dict[str, int] | None = None,
    ) -> T:
        """max_calls caps each tool by actual calls made (not turns). Once a tool's budget is used,
        further calls get an error result and the next turn offers only submit."""
        key = self._key(agent, model, system, user, allowed, schema.__name__)
        if hit := self._load(agent, key):
            tools.history.extend(tuple(h) for h in hit["history"])
            return schema.model_validate(hit["output"])
        start = len(tools.history)
        submit = _submit_tool(schema)
        all_tools = tools.definitions(allowed) + [submit]
        system = system + "\n\nWhen you have what you need, call the submit tool with your final answer."
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        used: dict[str, int] = {}
        budget = max_calls or {}

        def exhausted() -> bool:
            budgeted = [t for t in allowed if t in budget]
            return bool(budgeted) and all(used.get(t, 0) >= budget[t] for t in budgeted)

        for turn in range(max_turns):
            last = turn == max_turns - 1 or exhausted()
            # Tool loops are multi-turn; adaptive thinking signatures break after a tool_result.
            # Use the model-specific thinking config (Sonnet: between_tools; Opus: adaptive) so
            # submit stays structured JSON.
            resp = await self._create(
                agent,
                model,
                system=_system(system),
                messages=messages,
                tools=[submit] if last else all_tools,  # last turn: submitting is the only option
                max_tokens=max_tokens,
                thinking=_thinking_for(model),
            )
            messages.append({"role": "assistant", "content": resp.content})
            calls = [b for b in resp.content if b.type == "tool_use"]
            if not calls:
                self.trace.emit(agent, "nudge", summary="no tool call, reminding to submit")
                messages.append({"role": "user", "content": "Call the submit tool now with your final answer."})
                continue
            results = []
            for block in calls:
                if block.name == "submit":
                    try:
                        out = schema.model_validate(block.input)
                        self.trace.emit(agent, "output", schema=schema.__name__, summary=f"valid {schema.__name__}")
                        self._save(key, {"output": out.model_dump(), "history": tools.history[start:]})
                        return out
                    except ValidationError as exc:
                        results.append(
                            {"type": "tool_result", "tool_use_id": block.id, "is_error": True, "content": str(exc)}
                        )
                        continue
                if block.name not in allowed:
                    content, err = f"Tool {block.name} is not available to this agent.", True
                elif block.name in budget and used.get(block.name, 0) >= budget[block.name]:
                    self.trace.emit(agent, "budget", tool=block.name, summary=f"{block.name} budget used up")
                    content, err = (f"{block.name} budget used up ({budget[block.name]} calls). "
                                    "Submit your answer now with what you have."), True
                else:
                    used[block.name] = used.get(block.name, 0) + 1
                    content, err = await tools.call(agent, block.name, block.input), False
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": err})
            messages.append({"role": "user", "content": results})
        raise RuntimeError(f"{agent} did not submit within {max_turns} turns")
