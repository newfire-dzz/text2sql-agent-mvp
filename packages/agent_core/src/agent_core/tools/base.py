"""Tool 抽象基类。"""
from __future__ import annotations

import abc
from typing import Any


class Tool(abc.ABC):
    """所有工具的抽象基类。

    约定：
    - name: 工具名（小写、下划线或短横线，匹配 MCP 风格）
    - description: 给 LLM 看的简短说明
    - arguments_schema: 参数 JSON Schema（dict 形式），供 LLM function calling 使用
    - call(args) -> str: 同步调用入口，返回文本结果（会写入审计 observation）
    """

    name: str = ""
    description: str = ""
    arguments_schema: dict[str, Any] = {}

    @abc.abstractmethod
    def call(self, arguments: dict[str, Any]) -> str:
        """同步调用工具。返回字符串会被截断到 _MAX_OBSERVATION_CHARS。"""
        raise NotImplementedError

    def spec(self) -> dict[str, Any]:
        """生成 OpenAI function calling 格式的工具描述。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.arguments_schema,
            },
        }


# 单步工具返回内容最大长度（防止审计日志被灌爆）
_MAX_OBSERVATION_CHARS = 4000


def truncate_observation(text: str, limit: int = _MAX_OBSERVATION_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"