"""一句话生成报告 —— 演示 Agent OS 的典型场景。

这个 demo 展示讲稿 § 1.2 提到的「20% 复杂任务」场景：
一句话「帮我看下最近支付情况」→ Agent 拆成多步：
  1. 调 query 拿支付订单总数
  2. 调 query 拿按渠道分布
  3. 调 query 拿最近 7 天趋势
  4. 综合生成简短报告

使用方法：
  1. 确保 .env.local 配置了 TEXT2SQL_PROJECT_ROOT + LLM_API_KEY
  2. python examples/demo_report.py
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

# 把仓库根目录加到 PYTHONPATH，确保能找到 packages/agent_core
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "packages" / "agent_core" / "src"))

from agent_core.audit import StepAudit, default_audit_path  # noqa: E402
from agent_core.harness import Harness, HarnessPolicy  # noqa: E402
from agent_core.loop import TaskLoop  # noqa: E402
from agent_core.models import TaskInput, TaskResult  # noqa: E402
from agent_core.planner import LlmPlanner  # noqa: E402
from agent_core.tools.mcp_client import (  # noqa: E402
    Text2SqlMcpTool,
    load_text2sql_tools,
)
from agent_core.tools.registry import ToolRegistry  # noqa: E402


async def main() -> None:
    # 1. 加载 .env.local
    env_file = ROOT / ".env.local"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

    # 2. 构造运行时
    project_root = os.getenv("TEXT2SQL_PROJECT_ROOT")
    if not project_root:
        sys.exit("❌ TEXT2SQL_PROJECT_ROOT 未配置。请在 .env.local 设置 text2sql-mvp 仓库路径。")

    domain_id = os.getenv("DEMO_DOMAIN_ID", "demo-tenant-1")

    print("=" * 60)
    print("🤖 text2sql-agent-mvp · 一句话生成报告 demo")
    print("=" * 60)
    print(f"text2sql-mvp 路径: {project_root}")
    print(f"租户: {domain_id}")
    print(f"LLM: {os.getenv('LLM_MODEL', '?')}")
    print()

    # 3. 启动
    backend = Text2SqlMcpTool(project_root=project_root)
    registry = ToolRegistry()
    print("🔌 通过 MCP 加载 text2sql-mvp 工具...")
    tools = await load_text2sql_tools(backend)
    for t in tools:
        registry.register(t)
    print(f"   已加载 {len(tools)} 个工具: {registry.names()}")
    print()

    # 4. 构造 Planner + Loop
    harness = Harness(HarnessPolicy.from_env())
    audit = StepAudit(default_audit_path())
    planner = LlmPlanner(tool_specs=registry.specs_for_llm())
    loop = TaskLoop(planner=planner, registry=registry, harness=harness, audit=audit)

    # 5. 跑 demo
    goal = "帮我看下最近支付情况：总数多少、按渠道怎么分布、最近 7 天趋势如何"
    print(f"📝 目标: {goal}")
    print()
    print("⏳ Agent 正在思考 + 调用工具 ...")
    print()

    result: TaskResult = loop.run(
        TaskInput(goal=goal, domain_id=domain_id)
    )

    # 6. 打印审计轨迹
    print("─" * 60)
    print(f"📋 task_id: {result.task_id}")
    print(f"   status:  {result.status}")
    print(f"   步数:    {len(result.steps)}")
    print(f"   耗时:    {result.elapsed_ms}ms")
    print(f"   tokens:  {result.total_tokens}")
    print()
    for step in result.steps:
        print(f"── step {step.index} ──")
        if step.decision.thought:
            print(f"💭 思考: {step.decision.thought[:300]}")
        if step.decision.tool_call:
            tc = step.decision.tool_call
            print(f"🔧 工具: {tc.name}({tc.arguments})")
            print(f"⏱  {step.elapsed_ms}ms · {step.tokens_used} tokens")
            if step.observation:
                obs = step.observation[:400]
                print(f"📤 返回: {obs}{'...' if len(step.observation) > 400 else ''}")
        if step.error:
            print(f"❌ 错误: {step.error}")
        if step.decision.is_final:
            print(f"✅ 终步")
        print()

    print("─" * 60)
    print("📝 最终答案：")
    print()
    print(result.final_answer or "(无)")
    print()
    print("─" * 60)
    print(f"🔍 完整审计已写入: {default_audit_path()}")
    print(f"   可通过 GET /v1/task/{result.task_id} 查看")


if __name__ == "__main__":
    asyncio.run(main())