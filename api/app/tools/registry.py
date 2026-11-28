"""Tool abstraction and registry.

A tool declares its arguments as a Pydantic model; the JSON Schema sent to the model is
generated from it, and every model-supplied input is validated against it before the tool
runs. Invalid input, exceptions and timeouts become `is_error` tool results the model can
recover from instead of crashing the request.
"""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ValidationError

from app.llm.base import ToolCall, ToolResult, ToolSpec

if TYPE_CHECKING:
    from app.rag.retriever import Retriever

MAX_TOOL_OUTPUT_CHARS = 8000


@dataclass
class ToolContext:
    """Per-request state shared with tools."""

    retriever: Retriever | None = None
    #: Citations collected by retrieval tools during this request.
    citations: list[dict[str, Any]] = field(default_factory=list)


class Tool(ABC):
    """Base class for a callable tool."""

    name: ClassVar[str]
    description: ClassVar[str]
    Args: ClassVar[type[BaseModel]]
    timeout_s: ClassVar[float] = 15.0

    def spec(self) -> ToolSpec:
        schema = self.Args.model_json_schema()
        schema.pop("title", None)
        return ToolSpec(name=self.name, description=self.description, parameters=schema)

    @abstractmethod
    async def run(self, args: Any, ctx: ToolContext) -> str:
        """Execute with validated `args` and return text for the model."""


class ToolRegistry:
    """Holds the available tools and executes calls safely."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self, enabled: set[str] | None = None) -> list[ToolSpec]:
        return [t.spec() for name, t in self._tools.items() if enabled is None or name in enabled]

    async def execute(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(
                call.id,
                call.name,
                f"Unknown tool {call.name!r}. Available: {', '.join(self.names)}",
                is_error=True,
            )
        try:
            args = tool.Args.model_validate(call.arguments)
        except ValidationError as exc:
            detail = json.dumps(
                [{"field": ".".join(map(str, e["loc"])), "error": e["msg"]} for e in exc.errors()]
            )
            return ToolResult(call.id, call.name, f"Invalid arguments: {detail}", is_error=True)
        try:
            output = await asyncio.wait_for(tool.run(args, ctx), timeout=tool.timeout_s)
        except TimeoutError:
            return ToolResult(call.id, call.name, f"Tool timed out after {tool.timeout_s:g}s", is_error=True)
        except (ValueError, ArithmeticError, LookupError) as exc:
            return ToolResult(call.id, call.name, f"Error: {exc}", is_error=True)
        if len(output) > MAX_TOOL_OUTPUT_CHARS:
            output = output[:MAX_TOOL_OUTPUT_CHARS] + "\n...[truncated]"
        return ToolResult(call.id, call.name, output)
