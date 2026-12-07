"""Thin agent runtime over the Anthropic Messages API.

Two primitives, and every agent is built from one of them:

* ``structured``: one call, output forced through a ``submit`` tool whose
  input_schema is a Pydantic model. Invalid output is sent back as a tool
  error once, so the model can fix it.
* ``tool_loop``: the model may call MCP tools for several turns, then must
  finish by calling ``submit``. This is where the agent decides what to look up.
"""

from __future__ import annotations

import json
from typing import Any, TypeVar

from anthropic import AsyncAnthropic
from mcp import Client
from pydantic import BaseModel, ValidationError

from triage.trace import Trace

T = TypeVar("T", bound=BaseModel)


def _submit_tool(schema: type[BaseModel]) -> dict[str, Any]:
    return {
        "name": "submit",
        "description": f"Submit your final {schema.__name__}. Call this exactly once when done.",
        "input_schema": schema.model_json_schema(),
    }


def _system(text: str) -> list[dict[str, Any]]:
    # long, stable system prompts (skill text, documents) are cached across calls
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


class McpTools:
    """Adapts an MCP client session into Anthropic tool definitions and calls."""

    def __init__(self, client: Client, trace: Trace):
        self.client = client
        self.trace = trace
        self._defs: dict[str, dict[str, Any]] = {}
        self.history: list[tuple[str, dict[str, Any], str]] = []  # (tool, args, raw text)

    async def load(self) -> None:
        for t in (await self.client.list_tools()).tools:
            self._defs[t.name] = {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}

    def definitions(self, names: list[str]) -> list[dict[str, Any]]:
        return [self._defs[n] for n in names]

    async def call(self, agent: str, name: str, args: dict[str, Any]) -> str:
        self.trace.emit(agent, "tool_call", tool=name, args=args, summary=f"{name}({json.dumps(args)[:120]})")
        result = await self.client.call_tool(name, args)
        text = "\n".join(getattr(c, "text", "") for c in result.content)
        self.history.append((name, args, text))
        self.trace.emit(agent, "tool_result", tool=name, chars=len(text), is_error=bool(result.is_error))
        return text

    async def call_json(self, agent: str, name: str, args: dict[str, Any]) -> Any:
        self.trace.emit(agent, "tool_call", tool=name, args=args, summary=f"{name}({json.dumps(args)[:120]})")
        result = await self.client.call_tool(name, args)
        blocks = [json.loads(c.text) for c in result.content if getattr(c, "text", None)]
        return blocks[0] if len(blocks) == 1 else blocks


class LLM:
    def __init__(self, trace: Trace, client: Any | None = None):
        self.trace = trace
        self.client = client or AsyncAnthropic()

    async def _create(self, agent: str, model: str, **kwargs: Any) -> Any:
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
        )
        return resp

    async def structured(
        self, agent: str, model: str, system: str, user: str, schema: type[T], max_tokens: int = 8000
    ) -> T:
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        tool = _submit_tool(schema)
        for attempt in range(2):
            resp = await self._create(
                agent,
                model,
                system=_system(system),
                messages=messages,
                tools=[tool],
                tool_choice={"type": "tool", "name": "submit"},
                max_tokens=max_tokens,
            )
            block = next(b for b in resp.content if b.type == "tool_use")
            try:
                out = schema.model_validate(block.input)
                self.trace.emit(agent, "output", schema=schema.__name__, summary=f"valid {schema.__name__}")
                return out
            except ValidationError as exc:
                self.trace.emit(agent, "invalid", errors=exc.error_count(), summary=str(exc)[:200])
                if attempt == 1:
                    raise
                messages += [
                    {"role": "assistant", "content": resp.content},
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": block.id, "is_error": True, "content": str(exc)}
                        ],
                    },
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
        max_tokens: int = 4000,
    ) -> T:
        defs = tools.definitions(allowed) + [_submit_tool(schema)]
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        for turn in range(max_turns):
            last = turn == max_turns - 1
            resp = await self._create(
                agent,
                model,
                system=_system(system),
                messages=messages,
                tools=defs,
                # on the final turn, force a submission instead of another lookup
                tool_choice={"type": "tool", "name": "submit"} if last else {"type": "any"},
                max_tokens=max_tokens,
            )
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for block in (b for b in resp.content if b.type == "tool_use"):
                if block.name == "submit":
                    try:
                        out = schema.model_validate(block.input)
                        self.trace.emit(agent, "output", schema=schema.__name__, summary=f"valid {schema.__name__}")
                        return out
                    except ValidationError as exc:
                        results.append(
                            {"type": "tool_result", "tool_use_id": block.id, "is_error": True, "content": str(exc)}
                        )
                        continue
                if block.name not in allowed:
                    content, err = f"Tool {block.name} is not available to this agent.", True
                else:
                    content, err = await tools.call(agent, block.name, block.input), False
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": err})
            messages.append({"role": "user", "content": results})
        raise RuntimeError(f"{agent} did not submit within {max_turns} turns")
