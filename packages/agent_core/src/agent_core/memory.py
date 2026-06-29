"""Task memory：跨步累积的事实库。

区别于对话 history：
- 对话 history：原始 user / assistant / tool 消息流
- Task memory：已被验证、可被后续步骤直接复用的事实

讲稿 § 1.3 提到的 Agent OS 能力之一「Task memory」。
"""
from __future__ import annotations

import json
from typing import Any

from .models import TaskMemory, ToolCall


def summarize_tool_result(tool_call: ToolCall, observation: str) -> str:
    """把工具调用结果压成一句话摘要，避免 LLM 上下文被刷爆。"""
    text = observation.strip().replace("\n", " ")
    if len(text) > 200:
        text = text[:200] + "..."
    return f"{tool_call.name}({json.dumps(tool_call.arguments, ensure_ascii=False)[:80]}) -> {text}"


class MemoryStore:
    """TaskMemory 的薄包装，提供更友好的写入 API。"""

    def __init__(self, memory: TaskMemory | None = None) -> None:
        self.memory = memory or TaskMemory()

    def set_fact(self, key: str, value: Any) -> None:
        # Pydantic model 默认可变；但我们用的是 mutable 模型，这里允许直接改
        self.memory.facts[key] = value

    def add_sub_goal(self, goal: str) -> None:
        if goal and goal not in self.memory.sub_goals:
            self.memory.sub_goals.append(goal)

    def record_tool_result(self, tool_call: ToolCall, observation: str) -> None:
        summary = summarize_tool_result(tool_call, observation)
        self.memory.tool_result_summaries.append(summary)
        # 保留最近 20 条摘要，防止上下文过长
        if len(self.memory.tool_result_summaries) > 20:
            self.memory.tool_result_summaries = self.memory.tool_result_summaries[-20:]

    def to_prompt_section(self) -> str:
        """生成给 LLM 看的记忆摘要段落。"""
        parts: list[str] = []
        if self.memory.facts:
            parts.append("已知事实：")
            for k, v in list(self.memory.facts.items())[:10]:
                parts.append(f"  - {k}: {_stringify(v)}")
        if self.memory.sub_goals:
            parts.append("子目标：")
            for g in self.memory.sub_goals[:5]:
                parts.append(f"  - {g}")
        if self.memory.tool_result_summaries:
            parts.append("历史工具结果：")
            for s in self.memory.tool_result_summaries[-5:]:
                parts.append(f"  - {s}")
        return "\n".join(parts) if parts else "（暂无）"


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)