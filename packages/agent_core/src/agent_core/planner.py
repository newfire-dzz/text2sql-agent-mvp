"""LLM 规划器：每步调一次 LLM，让它决定调哪个工具或给出最终答案。

支持两种协议（通过 LLM_PROVIDER 环境变量切换）：
- openai（默认）：OpenAI 兼容协议（OpenAI / DeepSeek / 灵积 / 自托管 vLLM）
- anthropic：Anthropic 协议（Claude / 部分国内供应商如 minimaxi/anthropic）

输出 Parser：
- 若 LLM 返回 tool_calls（function calling）：转成 PlannerDecision(tool_call=...)
- 否则：把 content 当作 final_answer
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

from .memory import MemoryStore
from .models import PlannerDecision, Task, ToolCall

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_TEMPLATE = """你是 text2sql-agent-mvp，一个数据查询专家 Agent。

你的工作方式：
1. 认真阅读用户的总目标
2. 选择合适的工具一步步推进
3. 当你能给出完整答案时，设置 is_final=true 并给出 final_answer

工具列表（OpenAI function calling 格式）：
{tools_desc}

当前约束：
- 最多 {max_steps} 步
- 最多 {max_tokens} tokens
- 工具白名单：{allowed_tools_desc}

任务记忆：
{memory_section}

请在每一步返回：
- 若要调工具：返回 tool_call（含 name 和 arguments JSON）
- 若能给出最终答案：is_final=true 并附 final_answer
"""


def _format_tools_for_prompt(tool_specs: list[dict[str, Any]]) -> str:
    """把 OpenAI function calling 格式简化成纯文本，给 prompt 做兜底参考。"""
    lines: list[str] = []
    for spec in tool_specs:
        func = spec.get("function", {})
        lines.append(f"- {func.get('name')}: {func.get('description')}")
        params = func.get("parameters", {}).get("properties", {})
        if params:
            for pname, p in list(params.items())[:6]:
                ptype = p.get("type", "any") if isinstance(p, dict) else "any"
                lines.append(f"    - {pname}: {ptype}")
    return "\n".join(lines)


def _build_system_text(tool_specs: list[dict[str, Any]], memory: MemoryStore, harness) -> str:
    """构造 system prompt（两个 provider 共用）。"""
    allowed_desc = (
        "全部工具"
        if not harness.policy.allowed_tools
        else ", ".join(sorted(harness.policy.allowed_tools))
    )
    return SYSTEM_PROMPT_TEMPLATE.format(
        tools_desc=_format_tools_for_prompt(tool_specs),
        max_steps=harness.policy.max_steps,
        max_tokens=harness.policy.max_tokens,
        allowed_tools_desc=allowed_desc,
        memory_section=memory.to_prompt_section(),
    )


class LlmPlanner:
    """LLM Planner，根据 LLM_PROVIDER 自动选 OpenAI / Anthropic 协议。

    用法：
        planner = LlmPlanner(tool_specs=[...])      # 从 env 读
        planner = LlmPlanner(provider="anthropic", ...)  # 显式指定
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        tool_specs: list[dict[str, Any]] | None = None,
    ) -> None:
        self.provider = (provider or os.getenv("LLM_PROVIDER", "openai")).lower()
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        if not self.api_key:
            raise ValueError("LLM_API_KEY 未设置")
        self.tool_specs = tool_specs or []

        # 按 provider 选 SDK
        if self.provider == "openai":
            from openai import OpenAI
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        elif self.provider == "anthropic":
            from anthropic import Anthropic
            self._client = Anthropic(base_url=self.base_url, api_key=self.api_key)
        else:
            raise ValueError(
                f"未知 LLM_PROVIDER={self.provider!r}，支持: openai / anthropic"
            )

    # ────────────────────────────────────────────────────────────
    # 公共 API
    # ────────────────────────────────────────────────────────────

    def plan(self, task: Task, memory: MemoryStore, harness) -> tuple[PlannerDecision, int]:
        """调一次 LLM，返回 (decision, tokens_used)。"""
        if self.provider == "openai":
            return self._plan_openai(task, memory, harness)
        return self._plan_anthropic(task, memory, harness)

    # ────────────────────────────────────────────────────────────
    # OpenAI 路径
    # ────────────────────────────────────────────────────────────

    def _plan_openai(self, task, memory, harness) -> tuple[PlannerDecision, int]:
        messages = self._build_openai_messages(task, memory, harness)
        tools = self.tool_specs or None

        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice="auto" if tools else None,
            temperature=0.2,
        )

        tokens = 0
        if getattr(response, "usage", None):
            tokens = response.usage.total_tokens or 0

        return self._parse_openai_response(response), tokens

    def _build_openai_messages(self, task, memory, harness) -> list[dict[str, Any]]:
        system = _build_system_text(self.tool_specs, memory, harness)
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        messages.append({"role": "user", "content": task.input.goal})

        for step in task.steps:
            d = step.decision
            if d.thought:
                messages.append({"role": "assistant", "content": d.thought})
            if d.tool_call:
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"call_{step.index}",
                                "type": "function",
                                "function": {
                                    "name": d.tool_call.name,
                                    "arguments": json.dumps(
                                        d.tool_call.arguments, ensure_ascii=False
                                    ),
                                },
                            }
                        ],
                    }
                )
                if step.observation is not None:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": f"call_{step.index}",
                            "content": step.observation[:4000],
                        }
                    )
        return messages

    def _parse_openai_response(self, response) -> PlannerDecision:
        choice = response.choices[0]
        msg = choice.message
        thought = msg.content or ""

        if getattr(msg, "tool_calls", None):
            tc = msg.tool_calls[0]
            try:
                arguments = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                logger.warning("LLM 返回的 arguments 不是合法 JSON: %s", tc.function.arguments)
                arguments = {}
            return PlannerDecision(
                thought=thought,
                tool_call=ToolCall(name=tc.function.name, arguments=arguments),
                is_final=False,
            )

        final = thought.strip()
        return PlannerDecision(
            thought=thought,
            tool_call=None,
            final_answer=final or "(Agent 未给出明确答案)",
            is_final=True,
        )

    # ────────────────────────────────────────────────────────────
    # Anthropic 路径
    # ────────────────────────────────────────────────────────────

    def _plan_anthropic(self, task, memory, harness) -> tuple[PlannerDecision, int]:
        # Anthropic Messages API：
        # - system 是独立参数，不在 messages 里
        # - tools 是顶层参数（input_schema 格式而非 OpenAI 的 parameters）
        # - tool_choice 是 dict 而非 string
        system_text, anthropic_messages, anthropic_tools = self._build_anthropic_payload(
            task, memory, harness
        )

        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=4096,
            messages=anthropic_messages,
        )
        if system_text:
            kwargs["system"] = system_text
        if anthropic_tools:
            kwargs["tools"] = anthropic_tools
            kwargs["tool_choice"] = {"type": "auto"}

        response = self._client.messages.create(**kwargs)

        tokens = 0
        if getattr(response, "usage", None):
            tokens = (response.usage.input_tokens or 0) + (response.usage.output_tokens or 0)

        return self._parse_anthropic_response(response), tokens

    def _build_anthropic_payload(self, task, memory, harness) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        """构造 Anthropic Messages API 的 system / messages / tools 三件套。"""
        system_text = _build_system_text(self.tool_specs, memory, harness)
        messages: list[dict[str, Any]] = [{"role": "user", "content": task.input.goal}]

        # 重放历史步骤
        for step in task.steps:
            d = step.decision
            # assistant 这一轮：text + tool_use 块（如果有 tool_call）
            content_blocks: list[dict[str, Any]] = []
            if d.thought:
                content_blocks.append({"type": "text", "text": d.thought})
            if d.tool_call:
                content_blocks.append(
                    {
                        "type": "tool_use",
                        "id": f"toolu_{step.index}",
                        "name": d.tool_call.name,
                        "input": d.tool_call.arguments,
                    }
                )
            if content_blocks:
                messages.append({"role": "assistant", "content": content_blocks})

            # user 这一轮：tool_result 块（Anthropic 的 tool result 必须包在 user 里）
            if d.tool_call and step.observation is not None:
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": f"toolu_{step.index}",
                                "content": step.observation[:4000],
                            }
                        ],
                    }
                )

        # tools：OpenAI function calling 格式 → Anthropic tools 格式
        anthropic_tools: list[dict[str, Any]] = []
        for spec in self.tool_specs:
            func = spec.get("function", {})
            anthropic_tools.append(
                {
                    "name": func.get("name", ""),
                    "description": func.get("description", ""),
                    "input_schema": func.get("parameters", {"type": "object", "properties": {}}),
                }
            )

        return system_text, messages, anthropic_tools

    def _parse_anthropic_response(self, response) -> PlannerDecision:
        """把 Anthropic Message 解析成 PlannerDecision。

        content_blocks 里可能有：
        - {"type": "text", "text": "..."}        → thought
        - {"type": "tool_use", "name": ..., "input": {...}}  → tool_call
        - {"type": "thinking", ...}              → Claude 4 扩展思考，忽略
        """
        thought_parts: list[str] = []
        tool_call: ToolCall | None = None

        for block in response.content:
            btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
            if btype == "text":
                text = getattr(block, "text", "") or (block.get("text", "") if isinstance(block, dict) else "")
                if text:
                    thought_parts.append(text)
            elif btype == "tool_use":
                name = getattr(block, "name", "") or (block.get("name", "") if isinstance(block, dict) else "")
                inp = getattr(block, "input", None)
                if inp is None and isinstance(block, dict):
                    inp = block.get("input", {})
                tool_call = ToolCall(name=name, arguments=inp or {})
            # 其他类型（thinking / tool_result / ...）忽略

        thought = "\n".join(thought_parts).strip()

        if tool_call:
            return PlannerDecision(thought=thought, tool_call=tool_call, is_final=False)

        final = thought or "(Agent 未给出明确答案)"
        return PlannerDecision(thought=thought, tool_call=None, final_answer=final, is_final=True)