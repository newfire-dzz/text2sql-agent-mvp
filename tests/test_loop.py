"""测试 TaskLoop：用 mock planner / mock tool，验证流程。"""
import pytest

from agent_core.audit import StepAudit
from agent_core.harness import Harness, HarnessPolicy
from agent_core.loop import TaskLoop
from agent_core.models import PlannerDecision, TaskInput, ToolCall
from agent_core.planner import LlmPlanner
from agent_core.tools.base import Tool, truncate_observation
from agent_core.tools.registry import ToolRegistry


# ────────────────────────────────────────────────────────────
# Mock Planner：按预设决策序列返回
# ────────────────────────────────────────────────────────────

class SequencePlanner(LlmPlanner):
    """不调真实 LLM，按脚本返回决策。"""

    def __init__(self, decisions: list[PlannerDecision]) -> None:
        # 不调 super().__init__ —— 我们不走 OpenAI
        self._decisions = list(decisions)
        self.tool_specs: list = []
        self.calls = 0

    def plan(self, task, memory, harness):  # type: ignore[override]
        d = self._decisions[self.calls] if self.calls < len(self._decisions) else \
            PlannerDecision(is_final=True, final_answer="(已无更多决策)")
        self.calls += 1
        return d, 100     # mock 100 tokens/step


# ────────────────────────────────────────────────────────────
# Mock Tool：固定返回值
# ────────────────────────────────────────────────────────────

class EchoTool(Tool):
    name = "echo"
    description = "Echo back the arguments"
    arguments_schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    def call(self, arguments):
        return f"echo: {arguments.get('text', '')}"


class FailTool(Tool):
    name = "boom"
    description = "Always raises"
    arguments_schema: dict = {}

    def call(self, arguments):
        raise RuntimeError("simulated failure")


# ────────────────────────────────────────────────────────────
# 测试用例
# ────────────────────────────────────────────────────────────

def _make_loop(planner, registry, policy=None, tmp_path=None):
    audit = StepAudit(str(tmp_path / "audit.sqlite3") if tmp_path else ":memory:".replace(":memory:", str(tmp_path / "audit.sqlite3")) if tmp_path else "./audit/test_audit.sqlite3")
    import os
    if tmp_path:
        os.makedirs(tmp_path, exist_ok=True)
        audit = StepAudit(str(tmp_path / "audit.sqlite3"))
    else:
        # 用临时目录
        import tempfile
        tmp = tempfile.mkdtemp()
        audit = StepAudit(os.path.join(tmp, "audit.sqlite3"))
    harness = Harness(policy or HarnessPolicy())
    return TaskLoop(planner=planner, registry=registry, harness=harness, audit=audit), audit


def test_loop_terminates_on_is_final(tmp_path):
    registry = ToolRegistry()
    registry.register(EchoTool())

    decisions = [
        PlannerDecision(
            thought="我决定结束任务",
            is_final=True,
            final_answer="任务完成",
        ),
    ]
    planner = SequencePlanner(decisions)

    loop, audit = _make_loop(planner, registry, tmp_path=tmp_path)
    result = loop.run(TaskInput(goal="测试", domain_id="demo"))

    assert result.status == "ok"
    assert result.final_answer == "任务完成"
    assert len(result.steps) == 1
    assert audit.get_task(result.task_id) is not None


def test_loop_calls_tool_then_finishes(tmp_path):
    registry = ToolRegistry()
    registry.register(EchoTool())

    decisions = [
        PlannerDecision(
            thought="先调一下 echo",
            tool_call=ToolCall(name="echo", arguments={"text": "hello"}),
        ),
        PlannerDecision(
            thought="看到结果，结束",
            is_final=True,
            final_answer="完成",
        ),
    ]
    planner = SequencePlanner(decisions)

    loop, audit = _make_loop(planner, registry, tmp_path=tmp_path)
    result = loop.run(TaskInput(goal="测试", domain_id="demo"))

    assert result.status == "ok"
    assert result.final_answer == "完成"
    assert len(result.steps) == 2
    assert result.steps[0].observation == "echo: hello"
    assert result.steps[1].decision.is_final

    # 审计也应记录这两步
    steps_in_db = audit.get_steps(result.task_id)
    assert len(steps_in_db) == 2


def test_loop_records_tool_errors(tmp_path):
    registry = ToolRegistry()
    registry.register(FailTool())

    decisions = [
        PlannerDecision(
            thought="试试 boom",
            tool_call=ToolCall(name="boom", arguments={}),
        ),
        PlannerDecision(
            thought="出错了，结束",
            is_final=True,
            final_answer="失败收场",
        ),
    ]
    planner = SequencePlanner(decisions)

    loop, audit = _make_loop(planner, registry, tmp_path=tmp_path)
    result = loop.run(TaskInput(goal="测试", domain_id="demo"))

    # tool error 不应该让 task 整体失败；只是这一步记 error
    assert result.status == "ok"
    assert result.steps[0].error is not None
    assert "simulated failure" in result.steps[0].error


def test_loop_respects_tool_whitelist(tmp_path):
    """Harness 白名单里的工具应该被拦截。"""
    registry = ToolRegistry()
    registry.register(FailTool())

    decisions = [
        PlannerDecision(
            thought="试 boom",
            tool_call=ToolCall(name="boom", arguments={}),
        ),
        PlannerDecision(
            thought="被拒了，结束",
            is_final=True,
            final_answer="完成",
        ),
    ]
    planner = SequencePlanner(decisions)

    policy = HarnessPolicy(allowed_tools=frozenset({"query"}))   # 不含 boom
    loop, audit = _make_loop(planner, registry, policy=policy, tmp_path=tmp_path)
    result = loop.run(TaskInput(goal="测试", domain_id="demo"))

    assert result.status == "ok"
    assert "不在白名单" in result.steps[0].error
    assert "boom" in result.steps[0].error


def test_loop_budget_exceeded(tmp_path):
    registry = ToolRegistry()
    registry.register(EchoTool())

    # 一直调工具，不 finalize；预算耗尽时终止
    decisions = [
        PlannerDecision(
            thought=f"step {i}",
            tool_call=ToolCall(name="echo", arguments={"text": str(i)}),
        )
        for i in range(5)
    ]
    planner = SequencePlanner(decisions)

    policy = HarnessPolicy(max_steps=2)
    loop, audit = _make_loop(planner, registry, policy=policy, tmp_path=tmp_path)
    result = loop.run(TaskInput(goal="测试", domain_id="demo"))

    assert result.status == "budget_exceeded"
    assert "步数超限" in (result.error or "")


def test_loop_requires_domain_id(tmp_path):
    registry = ToolRegistry()
    registry.register(EchoTool())
    planner = SequencePlanner([])

    policy = HarnessPolicy(require_domain_id=True)
    loop, audit = _make_loop(planner, registry, policy=policy, tmp_path=tmp_path)
    result = loop.run(TaskInput(goal="测试", domain_id=None))

    assert result.status == "failed"
    assert "domain_id" in (result.error or "")


def test_truncate_observation():
    s = "x" * 5000
    out = truncate_observation(s, limit=100)
    assert len(out) < 200
    assert "truncated" in out