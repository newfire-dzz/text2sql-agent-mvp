"""数据契约：所有跨模块传递的对象都定义在这里。

设计原则：
- Pydantic BaseModel 而非 dataclass：自动校验、可序列化为 JSON（审计 / API）
- frozen=True：模型不可变，避免被运行中误改
- 字段名对齐 JSON camelCase，方便 MCP / API 输出
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TaskInput(BaseModel):
    """Agent 接收的输入：用户的总目标 + 上下文约束。"""

    model_config = ConfigDict(frozen=True)

    goal: str = Field(..., description="用户给 Agent 的总目标，如「查询最近支付订单数」")
    domain_id: str | None = Field(default=None, description="租户 ID，会注入到下游 SQL")
    user_id: str | None = Field(default=None, description="可选用户标识")
    extra: dict[str, Any] = Field(default_factory=dict, description="透传给下游的额外参数")


class ToolCall(BaseModel):
    """Agent 决定调用的一个工具。"""

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., description="工具名（如 'query'、'estimate'）")
    arguments: dict[str, Any] = Field(default_factory=dict, description="工具参数")


class PlannerDecision(BaseModel):
    """LLM 在每一步给出的决定：要么调用工具，要么给出最终答案。"""

    model_config = ConfigDict(frozen=True)

    thought: str = Field(default="", description="LLM 的思考文本（用于审计展示）")
    tool_call: ToolCall | None = Field(default=None, description="若非空则调用该工具")
    final_answer: str | None = Field(default=None, description="若非空则此步终止")
    is_final: bool = Field(default=False, description="是否终步（final_answer 非空时为 True）")


class Step(BaseModel):
    """Task loop 中的一步：LLM 决策 → 工具结果 → 审计字段。"""

    model_config = ConfigDict(frozen=True)

    index: int = Field(..., description="步序号，从 0 开始")
    decision: PlannerDecision = Field(..., description="LLM 在这一步的决定")
    observation: str | None = Field(default=None, description="工具返回的内容（脱敏后）")
    elapsed_ms: int = Field(default=0, description="本步耗时（毫秒）")
    tokens_used: int = Field(default=0, description="本步消耗的 token")
    error: str | None = Field(default=None, description="若工具调用失败，记录错误信息")


class TaskMemory(BaseModel):
    """任务级记忆：跨步累积的事实 / 子目标 / 工具结果摘要。

    区别于对话 history：这里存的是"已被验证的事实"，不只是消息。
    """

    model_config = ConfigDict(extra="allow")

    facts: dict[str, Any] = Field(default_factory=dict, description="键值事实（如 {'merchant_count': 128}）")
    sub_goals: list[str] = Field(default_factory=list, description="拆解出的子目标")
    tool_result_summaries: list[str] = Field(default_factory=list, description="每步工具结果的一句话摘要")


class Task(BaseModel):
    """一次 Agent 任务：input + 累计的 memory + 历史步骤 + 审计 ID。"""

    model_config = ConfigDict(extra="allow")

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="任务唯一 ID")
    input: TaskInput = Field(..., description="原始输入")
    memory: TaskMemory = Field(default_factory=TaskMemory, description="任务级记忆")
    steps: list[Step] = Field(default_factory=list, description="已完成的所有步骤")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TaskResult(BaseModel):
    """TaskLoop 的最终输出。"""

    model_config = ConfigDict(extra="allow")

    task_id: str
    status: str = Field(..., description="'ok' / 'rejected' / 'failed' / 'budget_exceeded'")
    final_answer: str | None = Field(default=None, description="Agent 给用户的最终答案")
    steps: list[Step] = Field(default_factory=list)
    elapsed_ms: int = Field(default=0)
    total_tokens: int = Field(default=0)
    error: str | None = Field(default=None)