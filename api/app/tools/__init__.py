"""Tools the agent can call."""

from app.tools.builtin import CalculatorTool, CurrentTimeTool, UnitConverterTool
from app.tools.registry import Tool, ToolContext, ToolRegistry
from app.tools.search import SearchDocumentsTool


def default_registry() -> ToolRegistry:
    """All built-in tools."""
    return ToolRegistry([CalculatorTool(), CurrentTimeTool(), UnitConverterTool(), SearchDocumentsTool()])


__all__ = ["Tool", "ToolContext", "ToolRegistry", "default_registry"]
