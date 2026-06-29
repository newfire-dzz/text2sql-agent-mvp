"""FastAPI Web 入口。

- 启动时一次性初始化：发现 text2sql-mvp 工具、构造 ToolRegistry
- /v1/task 接受用户目标，跑 TaskLoop，返回 TaskResult
- /chat 内嵌一个简单 HTML，能看 Agent 思考轨迹
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any


# Windows 兼容性：在 Windows 上，子进程 stdio 通信需要 ProactorEventLoop。
# 必须在事件循环被创建之前设置。
if sys.platform == "win32":
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
        logging.getLogger(__name__).info("Set WindowsProactorEventLoopPolicy")
    except AttributeError:
        pass

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from agent_core.audit import StepAudit, default_audit_path
from agent_core.harness import Harness, HarnessPolicy
from agent_core.loop import TaskLoop
from agent_core.models import TaskInput, TaskResult
from agent_core.planner import LlmPlanner
from agent_core.tools.mcp_client import (
    Text2SqlMcpTool,
    load_text2sql_tools,
)
from agent_core.tools.registry import ToolRegistry

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────
# 服务单例（在 FastAPI lifespan 中初始化一次）
# ────────────────────────────────────────────────────────────

class AgentService:
    """Agent 的运行时容器：所有依赖都在这里组装。"""

    def __init__(self) -> None:
        self.registry = ToolRegistry()
        self.harness = Harness(HarnessPolicy.from_env())
        self.audit = StepAudit(default_audit_path())
        self.planner: LlmPlanner | None = None
        self.loop: TaskLoop | None = None
        self.tools_info: list[dict[str, Any]] = []
        self.init_error: str | None = None       # 初始化失败时的错误信息


_service: AgentService | None = None
_init_lock = threading.Lock()


async def _initialize_service() -> AgentService:
    """启动时调用：发现 text2sql-mvp 工具 + 构造 Planner + Loop。

    优雅降级：如果 MCP 启动失败、LLM key 没配等，服务仍能起，但 /v1/task
    会返回 503 错误提示用户检查配置。
    """
    global _service

    with _init_lock:
        if _service is not None:
            return _service

        svc = AgentService()

        # 1. 通过 MCP 发现 text2sql-mvp 的工具
        project_root = os.getenv("TEXT2SQL_PROJECT_ROOT", "")
        if not project_root:
            svc.init_error = "TEXT2SQL_PROJECT_ROOT 未设置"
            logger.warning(svc.init_error + " — 服务将以降级模式启动")
        else:
            try:
                backend = Text2SqlMcpTool(project_root=project_root)
                logger.info("Discovering text2sql-mvp tools via MCP...")
                tools = await load_text2sql_tools(backend)
                for t in tools:
                    svc.registry.register(t)
                    svc.tools_info.append({"name": t.name, "description": t.description})
                logger.info("Loaded %d tools: %s", len(tools), svc.registry.names())
            except Exception as exc:
                svc.init_error = f"MCP 工具发现失败: {type(exc).__name__}: {exc}"
                logger.warning(svc.init_error + " — 服务将以降级模式启动")

        # 2. 构造 Planner（仅当 LLM key 已配置）
        if os.getenv("LLM_API_KEY"):
            try:
                svc.planner = LlmPlanner(tool_specs=svc.registry.specs_for_llm())
            except Exception as exc:
                logger.warning("LlmPlanner 构造失败: %s", exc)
                svc.planner = None

        # 3. 构造 TaskLoop（planner 失败时 loop = None，路由层会返回 503）
        if svc.planner is not None:
            svc.loop = TaskLoop(
                planner=svc.planner,
                registry=svc.registry,
                harness=svc.harness,
                audit=svc.audit,
            )

        _service = svc
        return svc


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan：启动时初始化，关闭时不特别处理。"""
    await _initialize_service()
    yield


app = FastAPI(
    title="text2sql-agent-mvp",
    description="Agent OS companion to text2sql-mvp. Implements Task loop / Tool registry / Task memory / Harness / Step-level audit.",
    version="0.1.0",
    lifespan=lifespan,
)


@lru_cache(maxsize=1)
def get_service() -> AgentService:
    """同步版本（路由里用）。首次调用前 lifespan 必须已经跑过。"""
    if _service is None:
        raise RuntimeError(
            "AgentService 未初始化。请确认 lifespan 已启动（运行 uvicorn 而非 import）。"
        )
    return _service


# ────────────────────────────────────────────────────────────
# Pydantic 路由模型
# ────────────────────────────────────────────────────────────

class TaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: str = Field(..., description="Agent 总目标")
    domain_id: str = Field(..., description="租户 ID（Harness 强制要求）")
    user_id: str | None = Field(default=None)


class TaskResponse(BaseModel):
    task_id: str
    status: str
    final_answer: str | None
    steps: list[dict[str, Any]]
    elapsed_ms: int
    total_tokens: int
    error: str | None = None


# ────────────────────────────────────────────────────────────
# 路由
# ────────────────────────────────────────────────────────────

@app.get("/health")
def health() -> dict[str, Any]:
    svc = get_service()
    healthy = svc.loop is not None and svc.init_error is None
    return {
        "status": "ok" if healthy else "degraded",
        "tools_loaded": len(svc.tools_info),
        "tools": [t["name"] for t in svc.tools_info],
        "max_steps": svc.harness.policy.max_steps,
        "max_tokens": svc.harness.policy.max_tokens,
        "init_error": svc.init_error,
    }


@app.post("/v1/task", response_model=TaskResponse)
def run_task(req: TaskRequest) -> TaskResponse:
    """跑一次 Agent task。返回完整审计轨迹。"""
    svc = get_service()
    if svc.loop is None:
        # 降级模式：服务起来了但 /v1/task 不能用
        raise HTTPException(
            status_code=503,
            detail=(
                "Agent 服务未就绪。"
                + (f" 原因：{svc.init_error}。" if svc.init_error else "")
                + " 请检查 .env.local 配置和 text2sql-mvp 路径。"
            ),
        )

    task_input = TaskInput(
        goal=req.goal,
        domain_id=req.domain_id,
        user_id=req.user_id,
    )
    # TaskLoop.run 是同步的；在 FastAPI 同步路由里直接调即可。
    result = svc.loop.run(task_input)

    return TaskResponse(
        task_id=result.task_id,
        status=result.status,
        final_answer=result.final_answer,
        steps=[_step_to_dict(s) for s in result.steps],
        elapsed_ms=result.elapsed_ms,
        total_tokens=result.total_tokens,
        error=result.error,
    )


@app.get("/v1/task/{task_id}")
def get_task(task_id: str) -> dict[str, Any]:
    svc = get_service()
    task = svc.audit.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"task {task_id} not found")
    steps = svc.audit.get_steps(task_id)
    return {"task": task, "steps": steps}


@app.get("/v1/tasks")
def list_tasks(limit: int = 20) -> dict[str, Any]:
    svc = get_service()
    return {"tasks": svc.audit.list_tasks(limit=limit)}


# ────────────────────────────────────────────────────────────
# 工具函数
# ────────────────────────────────────────────────────────────

def _step_to_dict(step) -> dict[str, Any]:
    d = step.decision
    return {
        "index": step.index,
        "thought": d.thought,
        "tool": d.tool_call.name if d.tool_call else None,
        "tool_args": d.tool_call.arguments if d.tool_call else None,
        "observation": step.observation,
        "elapsed_ms": step.elapsed_ms,
        "tokens_used": step.tokens_used,
        "error": step.error,
        "is_final": d.is_final,
        "final_answer": d.final_answer,
    }


# ────────────────────────────────────────────────────────────
# /chat 内嵌 HTML UI
# ────────────────────────────────────────────────────────────

CHAT_HTML = """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>text2sql-agent-mvp · 思考轨迹</title>
<style>
  body { font-family: -apple-system, "Segoe UI", sans-serif; max-width: 960px; margin: 24px auto; padding: 0 16px; color: #222; }
  h1 { font-size: 22px; }
  .row { display: flex; gap: 8px; margin-bottom: 12px; }
  input[type=text] { flex: 1; padding: 8px 12px; border: 1px solid #ccc; border-radius: 4px; font-size: 14px; }
  input[type=text][name=domain] { flex: 0 0 200px; }
  button { padding: 8px 16px; background: #2563eb; color: #fff; border: 0; border-radius: 4px; cursor: pointer; }
  button:disabled { background: #94a3b8; cursor: not-allowed; }
  .step { border-left: 3px solid #94a3b8; padding: 8px 12px; margin: 12px 0; background: #f8fafc; }
  .step.final { border-left-color: #16a34a; background: #f0fdf4; }
  .step.rejected { border-left-color: #dc2626; background: #fef2f2; }
  .step .thought { color: #475569; font-size: 13px; white-space: pre-wrap; }
  .step .tool { font-weight: 600; margin-top: 4px; }
  .step pre { background: #0f172a; color: #e2e8f0; padding: 8px; border-radius: 4px; overflow-x: auto; font-size: 12px; }
  .answer { padding: 16px; background: #ecfdf5; border: 1px solid #6ee7b7; border-radius: 6px; margin-top: 16px; white-space: pre-wrap; }
  .error { padding: 12px; background: #fef2f2; border: 1px solid #fca5a5; border-radius: 6px; color: #991b1b; }
  small { color: #64748b; }
</style>
</head>
<body>
<h1>text2sql-agent-mvp <small>· Agent OS 思考轨迹</small></h1>
<p><small>说明：这是一个手写版 Task loop。LLM 决定调哪个 text2sql-mvp 工具，每步审计落库。设置正确的 <code>TEXT2SQL_PROJECT_ROOT</code> + <code>LLM_API_KEY</code> 后启动 <code>./start.sh</code> 即可访问。</small></p>

<div class="row">
  <input type="text" id="goal" placeholder="给 Agent 一个目标，如「查询支付订单总数并按渠道分组」" value="查询支付订单总数，并按渠道统计分布">
  <input type="text" id="domain" placeholder="domain_id" value="demo-tenant-1">
  <button id="run">运行</button>
</div>

<div id="output"></div>

<script>
const $goal = document.getElementById('goal');
const $domain = document.getElementById('domain');
const $run = document.getElementById('run');
const $out = document.getElementById('output');

$run.addEventListener('click', async () => {
  $run.disabled = true;
  $out.innerHTML = '<p><small>运行中...</small></p>';
  try {
    const resp = await fetch('/v1/task', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        goal: $goal.value,
        domain_id: $domain.value,
      }),
    });
    const data = await resp.json();
    render(data);
  } catch (e) {
    $out.innerHTML = `<div class="error">请求失败: ${e.message}</div>`;
  } finally {
    $run.disabled = false;
  }
});

function render(data) {
  let html = `<p><small>task_id: <code>${data.task_id}</code> · status: <b>${data.status}</b> · elapsed: ${data.elapsed_ms}ms · tokens: ${data.total_tokens}</small></p>`;

  if (data.error) {
    html += `<div class="error">${escape(data.error)}</div>`;
  }

  for (const step of data.steps) {
    let cls = 'step';
    if (step.is_final) cls += ' final';
    if (step.error) cls += ' rejected';

    let inner = '';
    if (step.thought) inner += `<div class="thought">思考：${escape(step.thought)}</div>`;
    if (step.tool) {
      inner += `<div class="tool">→ 调工具：<code>${escape(step.tool)}</code></div>`;
      inner += `<pre>${escape(JSON.stringify(step.tool_args, null, 2))}</pre>`;
    }
    if (step.observation) {
      inner += `<div>↓ 工具返回：</div><pre>${escape(step.observation)}</pre>`;
    }
    if (step.error) {
      inner += `<div style="color:#dc2626">错误：${escape(step.error)}</div>`;
    }
    if (step.final_answer) {
      inner += `<div class="answer">${escape(step.final_answer)}</div>`;
    }
    inner += `<small>step ${step.index} · ${step.elapsed_ms}ms · ${step.tokens_used} tokens</small>`;

    html += `<div class="${cls}">${inner}</div>`;
  }

  $out.innerHTML = html;
}

function escape(s) {
  if (s == null) return '';
  return String(s).replace(/[<>&]/g, c => ({'<':'&lt;','>':'&gt;','&':'&amp;'}[c]));
}
</script>
</body>
</html>
"""


@app.get("/chat", response_class=HTMLResponse)
def chat() -> str:
    return CHAT_HTML