"""TaskLoop：Agent OS 的核心调度循环。

讲稿 § 1.3 提到的 Agent OS 第一能力「Task loop」：
感知 → 规划 → 调工具 → 观察 → 再规划，多步循环

实现策略（手写版，未来可换 LangGraph）：
1. for step in range(max_steps):
   a) planner.plan(task) → decision
   b) 若 decision.is_final → 终止
   c) 检查 harness 白名单
   d) registry.call(...) → observation
   e) 记录 Step（含耗时 / token / 错误）
   f) memory.record_tool_result(...)
   g) audit.record_step(...)
2. 异常（BudgetExceeded / Tool error / 任何）都优雅终止
"""
from __future__ import annotations

import logging
import time
from typing import Any

from .audit import StepAudit
from .harness import BudgetExceeded, Harness
from .memory import MemoryStore
from .models import Step, Task, TaskInput, TaskResult
from .planner import LlmPlanner
from .tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class TaskLoop:
    """核心调度循环。"""

    def __init__(
        self,
        *,
        planner: LlmPlanner,
        registry: ToolRegistry,
        harness: Harness,
        audit: StepAudit,
    ) -> None:
        self.planner = planner
        self.registry = registry
        self.harness = harness
        self.audit = audit

    def run(self, task_input: TaskInput) -> TaskResult:
        """执行一次 task，返回 TaskResult。

        关键不变量：
        - 即使中途出错也会返回 TaskResult（status=failed/rejected/budget_exceeded）
        - 每一步都写审计（除了终步）
        """
        start = time.monotonic()
        task = Task(input=task_input)
        memory = MemoryStore(task.memory)

        # 预检：必须传 domain_id
        try:
            self.harness.require_domain(task_input.domain_id)
        except BudgetExceeded as exc:
            return self._fail(task, str(exc), start)

        # 写 audit：开始
        self.audit.begin_task(
            task_id=task.id,
            goal=task_input.goal,
            domain_id=task_input.domain_id,
            user_id=task_input.user_id,
        )

        # 主循环
        while True:
            try:
                self.harness.check_step()       # 步数 +1，超限抛 BudgetExceeded
            except BudgetExceeded as exc:
                return self._budget_exceeded(task, str(exc), start)

            # 1) 规划：调 LLM 决策
            try:
                decision, tokens = self.planner.plan(task, memory, self.harness)
            except Exception as exc:
                logger.exception("planner.plan 失败")
                return self._fail(task, f"Planner error: {exc}", start)

            try:
                self.harness.add_tokens(tokens)
            except BudgetExceeded as exc:
                # 已经花了 token 但超预算，把这次决策记下来再终止
                step = Step(
                    index=len(task.steps),
                    decision=decision,
                    observation=None,
                    elapsed_ms=0,
                    tokens_used=tokens,
                    error=str(exc),
                )
                task.steps.append(step)
                self.audit.record_step(task.id, step)
                return self._budget_exceeded(task, str(exc), start)

            # 2) 终步判断
            if decision.is_final or decision.tool_call is None:
                step = Step(
                    index=len(task.steps),
                    decision=decision,
                    observation=None,
                    elapsed_ms=0,
                    tokens_used=tokens,
                )
                task.steps.append(step)
                self.audit.record_step(task.id, step)
                result = TaskResult(
                    task_id=task.id,
                    status="ok",
                    final_answer=decision.final_answer or decision.thought or "(无答案)",
                    steps=task.steps,
                    elapsed_ms=int((time.monotonic() - start) * 1000),
                    total_tokens=self.harness.tokens_used,
                )
                self.audit.finish_task(result)
                return result

            # 3) Harness 白名单
            if not self.harness.allow_tool(decision.tool_call.name):
                err = f"工具 {decision.tool_call.name} 不在白名单中（policy 拒绝）"
                step = Step(
                    index=len(task.steps),
                    decision=decision,
                    observation=None,
                    elapsed_ms=0,
                    tokens_used=tokens,
                    error=err,
                )
                task.steps.append(step)
                self.audit.record_step(task.id, step)
                memory.record_tool_result(decision.tool_call, f"[REJECTED] {err}")
                # 不直接终止，让 LLM 在下一步换一个工具
                continue

            # 4) 调工具（同步）
            step_start = time.monotonic()
            observation: str | None = None
            error: str | None = None
            try:
                observation = self.registry.call(
                    decision.tool_call.name,
                    decision.tool_call.arguments,
                )
            except Exception as exc:
                logger.exception("tool call 失败: %s", decision.tool_call.name)
                error = f"{type(exc).__name__}: {exc}"
                observation = f"[TOOL ERROR] {error}"

            elapsed_ms = int((time.monotonic() - step_start) * 1000)
            step = Step(
                index=len(task.steps),
                decision=decision,
                observation=observation,
                elapsed_ms=elapsed_ms,
                tokens_used=tokens,
                error=error,
            )
            task.steps.append(step)
            self.audit.record_step(task.id, step)
            memory.record_tool_result(decision.tool_call, observation or "")

            # 同步到 task.memory（让下次 planner 能看到）
            task.memory = memory.memory

    # —— 终止辅助 ——

    def _fail(self, task: Task, error: str, start: float) -> TaskResult:
        result = TaskResult(
            task_id=task.id,
            status="failed",
            final_answer=None,
            steps=task.steps,
            elapsed_ms=int((time.monotonic() - start) * 1000),
            total_tokens=self.harness.tokens_used,
            error=error,
        )
        self.audit.finish_task(result)
        return result

    def _budget_exceeded(self, task: Task, error: str, start: float) -> TaskResult:
        result = TaskResult(
            task_id=task.id,
            status="budget_exceeded",
            final_answer=None,
            steps=task.steps,
            elapsed_ms=int((time.monotonic() - start) * 1000),
            total_tokens=self.harness.tokens_used,
            error=error,
        )
        self.audit.finish_task(result)
        return result