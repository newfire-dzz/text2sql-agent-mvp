"""MCP 客户端：通过 stdio 启动 text2sql-mvp 的 MCP server 作为子进程。

设计要点：
- 每次调用启动一个新进程（stdio 模式）。轻量、隔离，但每次 ~200ms 启动成本
- 高级优化：可以改成"长连接 + session 池"，但 MVP 先简单
- 完全不 import text2sql_runtime —— 通过进程隔离
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .base import Tool

logger = logging.getLogger(__name__)


class Text2SqlMcpTool(Tool):
    """一个特殊 Tool：本身不直接执行，而是动态生成 text2sql-mvp 的所有工具。

    用法：
        mcp_tool = Text2SqlMcpTool(project_root="/path/to/text2sql-mvp")
        # 启动时调用一次：列出所有可用工具，注册到 registry
        specs = await mcp_tool.discover_tools()
        for spec in specs:
            registry.register(McpBackedTool(spec, mcp_tool))
    """

    name = "text2sql_mcp_backend"
    description = "Backend connector to text2sql-mvp via MCP (used internally)"

    def __init__(self, project_root: str | None = None) -> None:
        self.project_root = project_root or os.getenv(
            "TEXT2SQL_PROJECT_ROOT",
            "",
        )
        if not self.project_root:
            raise ValueError(
                "TEXT2SQL_PROJECT_ROOT 未设置。请在 .env.local 配置 text2sql-mvp 仓库路径。"
            )

    # —— 同步 call 入口：实际不推荐直接使用，应走 McpBackedTool ——
    def call(self, arguments: dict[str, Any]) -> str:
        raise NotImplementedError(
            "Text2SqlMcpTool 不直接被调用。请用 discover_tools() 获取子工具。"
        )

    # —— 异步接口 ——

    async def _with_session(self, fn):
        """启动 MCP 子进程，建立 session，执行回调。

        关键：text2sql-mvp 是 src layout，text2sql_mcp 包在 apps/mcp/src/ 下。
        如果 text2sql-mvp 没有 `pip install -e .`，子进程会找不到模块。
        这里自动探测 apps/mcp/src 路径，加到 PYTHONPATH 里。
        """
        env = {
            **os.environ,
            "PYTHONIOENCODING": "utf-8",
            "TEXT2SQL_PROJECT_ROOT": str(Path(self.project_root).resolve()),
        }

        # 自动探测 text2sql-mvp 的 src 路径，加到子进程 PYTHONPATH
        extra_paths = self._discover_python_paths()
        if extra_paths:
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                os.pathsep.join(extra_paths + ([existing] if existing else []))
            )

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "text2sql_mcp.server"],
            env=env,
        )
        async with stdio_client(params) as (stdio, write):
            async with ClientSession(stdio, write) as session:
                await session.initialize()
                return await fn(session)

    def _discover_python_paths(self) -> list[str]:
        """探测 text2sql-mvp 的 src 路径，让子进程能找到 text2sql_mcp / text2sql_runtime / text2sql_api。

        探测位置：
        1. TEXT2SQL_PROJECT_ROOT/apps/mcp/src
        2. TEXT2SQL_PROJECT_ROOT/apps/api/src
        3. TEXT2SQL_PROJECT_ROOT/packages/text2sql_runtime/src
        """
        paths: list[str] = []
        for sub in ("apps/mcp/src", "apps/api/src", "packages/text2sql_runtime/src"):
            candidate = Path(self.project_root) / sub
            if candidate.exists():
                paths.append(str(candidate.resolve()))
        return paths

    async def discover_tools(self) -> list[dict[str, Any]]:
        """列出 text2sql-mvp 暴露的所有 MCP 工具，返回 LLM 友好的 spec 列表。"""

        async def _list(session: ClientSession) -> list[dict[str, Any]]:
            resp = await session.list_tools()
            specs: list[dict[str, Any]] = []
            for tool in resp.tools:
                # tool.inputSchema 是 MCP 约定的 JSON Schema；可能为 dict 或 None
                schema = tool.inputSchema or {"type": "object", "properties": {}}
                # 去掉 MCP 强制要求的 $schema / additionalProperties 限制，让 LLM 更易接受
                if isinstance(schema, dict):
                    schema = {
                        k: v for k, v in schema.items() if k != "$schema"
                    }
                specs.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description or "",
                            "parameters": schema,
                        },
                    }
                )
            return specs

        return await self._with_session(_list)

    async def call_remote(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """真正调用 text2sql-mvp 的某个 MCP 工具。"""

        async def _call(session: ClientSession) -> str:
            result = await session.call_tool(tool_name, arguments or {})
            # result.content 是 list[TextContent | ...]
            parts: list[str] = []
            for content in result.content:
                text = getattr(content, "text", None)
                if text:
                    parts.append(text)
                else:
                    parts.append(json.dumps(content.model_dump(), ensure_ascii=False))
            return "\n".join(parts) if parts else ""

        return await self._with_session(_call)


class McpBackedTool(Tool):
    """把 text2sql-mvp 的单个 MCP 工具包装成本地 Tool（同步 call 入口）。

    设计动机：ToolRegistry.call 是同步接口（loop.py 用），
    但 MCP call_tool 是异步。通过 run_until_complete 在 asyncio loop 里跑。
    """

    def __init__(self, spec: dict[str, Any], backend: Text2SqlMcpTool) -> None:
        func = spec.get("function", {})
        self.name = func.get("name", "")
        self.description = func.get("description", "")
        self.arguments_schema = func.get("parameters", {"type": "object"})
        self._backend = backend

    def call(self, arguments: dict[str, Any]) -> str:
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        if loop.is_running():
            # 在已有 loop 里（FastAPI / pytest-asyncio），用 run_coroutine_threadsafe
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                future = ex.submit(
                    asyncio.run, self._backend.call_remote(self.name, arguments)
                )
                return future.result()
        else:
            return loop.run_until_complete(
                self._backend.call_remote(self.name, arguments)
            )


async def load_text2sql_tools(
    backend: Text2SqlMcpTool,
) -> list[McpBackedTool]:
    """启动一次 MCP server，列出所有工具，把每个都包装成本地 Tool。

    使用：
        backend = Text2SqlMcpTool(project_root=...)
        tools = await load_text2sql_tools(backend)
        for t in tools:
            registry.register(t)
    """
    specs = await backend.discover_tools()
    return [McpBackedTool(spec, backend) for spec in specs]