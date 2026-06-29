"""Tool registry：统一管理所有工具，提供 specs 给 LLM。"""
from __future__ import annotations

from typing import Any

from .base import Tool, truncate_observation


class ToolRegistry:
    """Tool 注册表。

    使用方式：
        registry = ToolRegistry()
        registry.register(MyTool())
        specs = registry.specs_for_llm()        # 给 LLM 的工具描述
        result = registry.call("query", {...})  # 实际调用
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError(f"Tool {tool!r} has empty name")
        if tool.name in self._tools:
            raise ValueError(f"Tool {tool.name!r} already registered")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        raw = self._tools[name].call(arguments or {})
        return truncate_observation(str(raw))

    def specs_for_llm(self) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]

    def __contains__(self, name: str) -> bool:
        return name in self._tools