# text2sql-agent-mvp

> **Agent OS 搭档 · text2sql-mvp 的"专家模式"实现**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()
[![MCP](https://img.shields.io/badge/MCP-1.0%2B-orange)]()

一个手写版 Agent 循环，通过 **MCP 协议**调用 [`text2sql-mvp`](https://github.com/xiexiaojing/text2sql-mvp) 作为唯一 Tool 后端，实现 text2sql-mvp 讲稿 § 1.3 定义的 **Agent OS 五项核心能力**。

---

## 这是什么

`text2sql-mvp` 实现了 **快速模式 Text2SQL**（80% 高频、口径固定的统计问数，走模板 + 护栏，LLM ≤ 1 次）。

`text2sql-agent-mvp`（**本仓库**）实现了 **专家模式 Agent OS**（20% 复杂任务：跨步推理、调研、写报告，允许多次 LLM 调用），通过 MCP 把 text2sql-mvp 当作"受控工具集"使用。

> 讲稿原话：**「互补，不是二选一」**。会话内一般不混用两种架构。

---

## Agent OS 五项能力对照

| 能力（讲稿 § 1.3） | 实现位置 |
|---|---|
| **Task loop**（感知 → 规划 → 调工具 → 观察 → 再规划） | `agent_core.loop.TaskLoop` |
| **Tool registry**（统一注册 / 鉴权 / 审计） | `agent_core.tools.registry.ToolRegistry` |
| **Task memory**（任务级中间状态） | `agent_core.memory.MemoryStore` |
| **Policy / Harness**（步数 / token 预算、工具白名单） | `agent_core.harness.Harness` |
| **Step-level audit**（每一步可回放） | `agent_core.audit.StepAudit`（SQLite） |

---

## 架构

```
┌─────────────────────────────────────────────┐
│  text2sql-agent-mvp（本仓库）                  │
│                                              │
│  ┌──────────────────────────────────────┐   │
│  │ FastAPI  Web UI                      │   │
│  │ apps/web/src/text2sql_agent_web/     │   │
│  └──────────────────────────────────────┘   │
│                  │                           │
│  ┌───────────────▼──────────────────────┐   │
│  │ TaskLoop  (手写版 for-loop)           │   │
│  │ packages/agent_core/src/...          │   │
│  │                                       │   │
│  │  LlmPlanner ─→ OpenAI 兼容 LLM        │   │
│  │       │                              │   │
│  │       ▼                              │   │
│  │  Harness  (步数/token/白名单预算)     │   │
│  │  Memory   (任务级事实库)              │   │
│  │  Audit    (每步落 SQLite)             │   │
│  │       │                              │   │
│  │       ▼                              │   │
│  │  ToolRegistry ─→ MCP client          │   │
│  └──────────────────────────────────────┘   │
│                  │                           │
└──────────────────┼──────────────────────────┘
                   │  MCP 协议（stdio）
                   ▼
┌─────────────────────────────────────────────┐
│  text2sql-mvp（被当作 Tool 后端）              │
│  python -m text2sql_mcp.server               │
│                                              │
│  暴露工具：health / query / estimate /       │
│           schema_summary / audit /           │
│           unsupported_questions              │
└─────────────────────────────────────────────┘
```

---

## 快速开始

### 前置条件

1. Python ≥ 3.10
2. 已克隆 [`text2sql-mvp`](https://github.com/xiexiaojing/text2sql-mvp) 到本地
3. 有任意 OpenAI 兼容 LLM 的 API key（OpenAI / DeepSeek / 灵积 / 自托管 vLLM 都行）

### 安装

```bash
git clone https://github.com/your/text2sql-agent-mvp.git
cd text2sql-agent-mvp
pip install -e .
cp .env.example .env.local
```

### 配置 `.env.local`

```bash
TEXT2SQL_PROJECT_ROOT=/path/to/text2sql-mvp    # 必填
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-your-key-here
LLM_MODEL=gpt-4o-mini
AGENT_MAX_STEPS=10
AGENT_MAX_TOKENS=8000
```

### 启动

```bash
./start.sh
# 浏览器打开 http://127.0.0.1:8788/chat
```

### 运行 demo

```bash
python examples/demo_report.py
```

---

## API 速查

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 + 已加载工具列表 |
| GET | `/chat` | 内嵌 HTML UI（看 Agent 思考轨迹） |
| POST | `/v1/task` | 跑一次 Agent task |
| GET | `/v1/task/{id}` | 拉取某次 task 的完整审计 |
| GET | `/v1/tasks` | 列出最近任务 |

### `POST /v1/task` 示例

```bash
curl -X POST http://127.0.0.1:8788/v1/task \
  -H 'Content-Type: application/json' \
  -d '{
    "goal": "查询支付订单总数，并按渠道统计分布",
    "domain_id": "demo-tenant-1"
  }'
```

返回结构：

```json
{
  "task_id": "uuid",
  "status": "ok",
  "final_answer": "...",
  "steps": [
    {
      "index": 0,
      "thought": "我先查询总数",
      "tool": "query",
      "tool_args": {"question": "支付订单总数", "domainId": "demo-tenant-1"},
      "observation": "{...}",
      "elapsed_ms": 320,
      "tokens_used": 150
    },
    ...
  ],
  "elapsed_ms": 1500,
  "total_tokens": 600
}
```

---

## 仓库结构

```
text2sql-agent-mvp/
├── README.md
├── pyproject.toml
├── .env.example
├── start.sh
├── apps/web/src/text2sql_agent_web/   # FastAPI 入口
│   └── main.py                         # /v1/task / /chat / /health
├── packages/agent_core/src/agent_core/ # 核心库
│   ├── models.py                       # Pydantic 数据类
│   ├── loop.py                         # TaskLoop（手写版）
│   ├── planner.py                      # LlmPlanner（OpenAI 兼容）
│   ├── harness.py                      # 步数/token/白名单
│   ├── memory.py                       # 任务级记忆
│   ├── audit.py                        # SQLite 步骤审计
│   └── tools/
│       ├── base.py                     # Tool 抽象基类
│       ├── registry.py                 # ToolRegistry
│       └── mcp_client.py               # 调 text2sql-mvp MCP
├── tests/                              # 单元测试
│   ├── test_harness.py
│   ├── test_loop.py
│   ├── test_memory.py
│   └── test_audit.py
└── examples/
    └── demo_report.py                  # "一句话生成报告" demo
```

---

## 与 text2sql-mvp 的边界

| 维度 | text2sql-mvp | text2sql-agent-mvp（本仓库） |
|---|---|---|
| 定位 | 快速模式 | 专家模式 Agent OS |
| 路径 | 召回 → 精排 → 模板 → 护栏 | 规划 → 多步推理 → 多次调工具 |
| LLM 次数 | 最多 1 次 | 允许多次 |
| 响应 | 目标 ~1 秒 | 分钟级可接受 |
| 输出 | 可枚举的 SQL + 图表 | 跨步调研 + 报告 |
| 工具后端 | 自己的护栏 + 数据库 | text2sql-mvp（MCP） |
| 接入方式 | HTTP / MCP | HTTP（自己的 Web UI） |

> **核心原则**：Agent 不直接写 SQL，所有数据访问都走 text2sql-mvp 的受控路径。

---

## 测试

```bash
pip install -e .[dev]
pytest tests/ -v
```

测试**不依赖真实 LLM / MCP server**，用 mock 跑：
- `test_harness.py`：预算 / 白名单
- `test_loop.py`：用脚本化 Planner 跑完整 task 流程
- `test_memory.py`：事实 / 子目标 / 摘要累积
- `test_audit.py`：SQLite 持久化

---

## 路线图

### MVP（当前）

- ✅ 手写 Task loop
- ✅ MCP 客户端（stdio）
- ✅ Tool registry + Harness + Memory + Audit
- ✅ OpenAI 兼容 LLM Planner
- ✅ FastAPI 简单 Web UI

### 第二阶段

- 🔲 把手写 loop 改成 LangGraph 状态机
- 🔲 多 Agent 协作（planner / executor / reporter）
- 🔲 并行工具调用
- 🔲 Human-in-the-loop（关键步暂停等人确认）
- 🔲 Agent 自身暴露成 MCP server（让 Claude Desktop / Cursor 调用）

### 第三阶段

- 🔲 持久化对话历史（多租户）
- 🔲 复杂 Web 可视化（图表、动画）
- 🔲 RBAC / 权限模型

---

## 致谢

- [`text2sql-mvp`](https://github.com/xiexiaojing/text2sql-mvp) —— 提供 SQL 工具后端与"快速模式 vs 专家模式"的整套设计哲学
- [Anthropic MCP](https://modelcontextprotocol.io) —— 提供 Tool ↔ Agent 的标准协议
- [OpenAI Function Calling](https://platform.openai.com/docs/guides/function-calling) —— LLM 选工具的接口标准

---

## License

MIT